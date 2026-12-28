// Global affine alignment, one warp per pair. Compatible with frozen scalar affine_ref.so.
// All recurrence operations are binary32. No approximate divisions or reassociation.
#include "ultra_affine.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include <type_traits>
#include <stdexcept>
#include <string>

namespace {
constexpr int W = 32, WPB = 4;
constexpr float BAD = -1.e12f, OPEN = 8.f, EXT = .4f;
struct Task {
    UaPair p;
    int out, map;
    uint32_t history;
};
static_assert(sizeof(Task)==32 && sizeof(UaPair)==20, "ABI");
__device__ __forceinline__ float border(int steps) {
    return steps ? -OPEN - EXT * (steps-1) : 0.f;
}

// Cells for a warp step are contiguous. For a cell (i,j), using zero-based
// indices, its step is i+floor(j/K). Extra columns are only downstream of
// the real columns. There is no path from the padding into a valid cell.
template<int K, bool XYZ, bool Trace>
__global__ void advance(const Task *__restrict__ jobs, int count,
                        const void *__restrict__ bank, float *__restrict__ scores,
                        unsigned char *__restrict__ history) {
    int lane = threadIdx.x % W;
    int job = blockIdx.x * WPB + threadIdx.x / W;
    if (job >= count) return;
    Task task = jobs[job];
    const int n = task.p.n, m = task.p.m, start = lane*K;
    const int last = (m-1)/K;
    const float3 *coords = static_cast<const float3*>(bank);
    const unsigned char *seq = static_cast<const unsigned char*>(bank);
    float h[K], v[K];
    using T = typename std::conditional<XYZ, float3, unsigned char>::type;
    T y[K];
    #pragma unroll
    for (int r = 0; r < K; ++r) {
        h[r] = border(start+r+1);
        v[r] = BAD;
        const int col = task.p.target + min(start+r,m-1);
        if constexpr(XYZ) y[r] = coords[col];
        else y[r] = seq[col];
    }
    float right=BAD, gap=BAD, corner=border(start);
    for (int step = 0; step < n+last; ++step) {
        // The previous lane computed this row's left boundary one step ago.
        float left = __shfl_up_sync(0xffffffff, right, 1);
        float horizontal = __shfl_up_sync(0xffffffff, gap, 1);
        int i = step-lane;
        if ((unsigned)i >= (unsigned)n || lane>last) continue;
        if (!lane) {left=border(i+1); horizontal=BAD;}
        float diag=corner;
        corner=left;
        T x;
        if constexpr(XYZ) x=coords[task.p.query+i];
        else x=seq[task.p.query+i];
        unsigned char *dst=nullptr;
        if constexpr(Trace) dst=history + task.history + step*(W*K) + start;
        unsigned word=0;
        #pragma unroll
        for (int r=0; r<K; ++r) {
            const float old=h[r], vi=v[r]-EXT, vo=old-OPEN;
            const float hi=horizontal-EXT, ho=left-OPEN;
            unsigned tr=(vi>=vo ? 4u : 0u) | (hi>=ho ? 8u : 0u);
            const float vertical=vi < vo ? vo : vi;
            horizontal=hi < ho ? ho : hi;
            float s;
            if constexpr(XYZ) {
                const float u=x.x-y[r].x, w=x.y-y[r].y, z=x.z-y[r].z;
                s=1.f/(1.f+(u*u+w*w+z*z)*task.p.scale)-.075f;
            } else {
                s=(x==y[r] && x!='N') ? 2.f : -1.5f;
            }
            float best=diag+s;
            unsigned side=0;
            if (vertical>best) {best=vertical; side=1;}
            if (horizontal>best) {best=horizontal; side=2;}
            v[r]=vertical;
            diag=old;
            h[r]=left=best;
            if constexpr(Trace) {
                word |= (tr|side) << (8*(r%4));
                if constexpr(K==1) *dst=(unsigned char)word;
                else if constexpr(K==2) {
                    if (r==1) *reinterpret_cast<uint16_t*>(dst)=(uint16_t)word;
                } else if ((r%4)==3) {
                    reinterpret_cast<unsigned*>(dst)[r/4]=word;
                    word=0;
                }
            }
        }
        right=left;
        gap=horizontal;
    }
    if (lane==last) {
        float answer=BAD;
        #pragma unroll
        for (int r=0; r<K; ++r) if (start+r==m-1) answer=h[r];
        scores[task.out]=answer;
    }
}

// Independent traceback, one thread per pair. Explicitly assign every
// query position on both diagonal and vertical moves and at the leading gap.
template<int K>
__global__ void backtrack(const Task *__restrict__ jobs, int count,
                          const unsigned char *__restrict__ history,
                          int *__restrict__ maps) {
    int job=blockIdx.x*blockDim.x+threadIdx.x;
    if (job>=count) return;
    Task t=jobs[job];
    const unsigned char *p=history+t.history;
    int *out=maps+t.map;
    int i=t.p.n, j=t.p.m, state=0;
    while (i>0 && j>0) {
        unsigned code=p[(i-1+(j-1)/K)*(W*K)+j-1];
        if (!state) state=code&3;
        if (state==1) {
            out[--i]=-1;
            if (!(code&4)) state=0;
        } else if (state==2) {
            --j;
            if (!(code&8)) state=0;
        } else {
            out[--i]=--j;
        }
    }
    while(i>0) out[--i]=-1;
}

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
thread_local char error_buf[512];
#define CHECK(op) do { cudaError_t rc=(op); if (rc != cudaSuccess) \
    throw std::runtime_error(std::string(#op) + ": " + cudaGetErrorString(rc)); } while(0)
struct DeviceSpace {
    unsigned char *data=nullptr;
    cudaEvent_t start=nullptr,forward=nullptr,end=nullptr;
    ~DeviceSpace(){
        if(data) cudaFree(data);
        if(start) cudaEventDestroy(start);
        if(forward) cudaEventDestroy(forward);
        if(end) cudaEventDestroy(end);
    }
};
constexpr int width[]={1,2,4,8,16,24};
constexpr int groups=sizeof(width)/sizeof(width[0]);
struct Index {
    int base[groups]={}, size[groups]={};
};

template<int K>
void launch(int mode, bool trace, bool reverse, int count, const Task* d, const void* bank,
            float *scores, int *maps, unsigned char *history) {
    if(!count) return;
    if (reverse) {
        backtrack<K><<<(count+127)/128,128>>>(d,count,history,maps);
    } else {
        const int blocks=(count+WPB-1)/WPB;
        #define RUN(X,T) advance<K,X,T><<<blocks,WPB*W>>>(d,count,bank,scores,history)
        if (mode==0) {if(trace) RUN(false,true); else RUN(false,false);}
        else {if(trace) RUN(true,true); else RUN(true,false);}
        #undef RUN
    }
    CHECK(cudaGetLastError());
}
size_t padded(size_t n) {return (n+255)&~size_t(255);}
static int bucket(int m) {
    int g=0;
    while(g<groups && m>W*width[g]) ++g;
    return g;
}
} // namespace

extern "C" const char* ua_error(){return error_buf;}

extern "C" int ua_gpu(int mode, int bases, const void *bank, int count, const UaPair *pairs,
                      float *scores, int *maps, UaStats *stats) {
    try {
        const auto t0=Clock::now();
        if ((mode!=0 && mode!=2) || count<=0 || !pairs || !scores || !bank || !stats || bases<=0)
            throw std::invalid_argument("invalid batch or mode");
        *stats={};
        Index ix;
        for(int a=0;a<count;++a) {
            const auto &p=pairs[a];
            int b=bucket(p.m);
            if (p.m<1 || b==groups || p.n<1 || p.n>8192 || p.query<0 || p.target<0 ||
                p.query>bases-p.n || p.target>bases-p.m ||
                (mode==2 && (!std::isfinite(p.scale) || p.scale<=0)))
                throw std::invalid_argument("invalid pair indices, lengths or scale");
            ++ix.size[b];
        }
        for(int b=1;b<groups;++b) ix.base[b]=ix.base[b-1]+ix.size[b-1];
        std::vector<Task> packed(count);
        Index cursor=ix;
        size_t nh=0,nmap=0;
        for(int a=0;a<count;++a) {
            const auto &p=pairs[a];
            int b=bucket(p.m);
            packed[cursor.base[b]++]={p,a,(int)nmap,(uint32_t)nh};
            if(maps) {
                nh+=size_t(p.n+W-1)*W*width[b];
                nmap+=p.n;
                if (nh>UINT32_MAX || nmap>INT32_MAX) throw std::length_error("split traceback batch");
            }
        }
        const size_t bank_b=size_t(bases)*(mode==2?sizeof(float3):1);
        const size_t jobs_b=sizeof(Task)*count, scores_b=sizeof(float)*count, maps_b=nmap*sizeof(int);
        const size_t jobs_at=padded(bank_b), scores_at=jobs_at+padded(jobs_b),
                     maps_at=scores_at+padded(scores_b), hist_at=maps_at+padded(maps_b);
        stats->bytes=hist_at+nh;
        if (stats->bytes>(uint64_t(14)<<30)) throw std::length_error("split batch before GPU allocation");
        const auto t1=Clock::now();
        DeviceSpace mem;
        CHECK(cudaSetDevice(0));
        CHECK(cudaEventCreate(&mem.start));
        CHECK(cudaEventCreate(&mem.forward));
        CHECK(cudaEventCreate(&mem.end));
        size_t available,total;
        CHECK(cudaMemGetInfo(&available,&total));
        stats->free_before=available;
        stats->gpu_total=total;
        CHECK(cudaMalloc(&mem.data,stats->bytes));
        auto *tasks=reinterpret_cast<Task*>(mem.data+jobs_at);
        auto *out=reinterpret_cast<float*>(mem.data+scores_at);
        auto *path=reinterpret_cast<int*>(mem.data+maps_at);
        auto *hist=mem.data+hist_at;
        const auto t2=Clock::now();
        CHECK(cudaMemcpy(mem.data,bank,bank_b,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(tasks,packed.data(),jobs_b,cudaMemcpyHostToDevice));
        const auto t3=Clock::now();
        auto dispatch=[&](bool reverse) {
            #define DISPATCH(b,k) launch<k>(mode,maps!=nullptr,reverse,ix.size[b],tasks+ix.base[b],mem.data,out,path,hist)
            DISPATCH(0,1); DISPATCH(1,2); DISPATCH(2,4);
            DISPATCH(3,8); DISPATCH(4,16); DISPATCH(5,24);
            #undef DISPATCH
        };
        CHECK(cudaEventRecord(mem.start));
        dispatch(false);
        CHECK(cudaEventRecord(mem.forward));
        if (maps) dispatch(true);
        CHECK(cudaEventRecord(mem.end));
        CHECK(cudaDeviceSynchronize());
        const auto t4=Clock::now();
        CHECK(cudaMemcpy(scores,out,scores_b,cudaMemcpyDeviceToHost));
        if (maps) CHECK(cudaMemcpy(maps,path,maps_b,cudaMemcpyDeviceToHost));
        const auto t5=Clock::now();
        float forward=0,reverse=0;
        CHECK(cudaEventElapsedTime(&forward,mem.start,mem.forward));
        if (maps) CHECK(cudaEventElapsedTime(&reverse,mem.forward,mem.end));
        stats->forward_ms=forward;
        stats->traceback_ms=reverse;
        CHECK(cudaMemGetInfo(&available,&total));
        stats->free_allocated=available;
        CHECK(cudaFree(mem.data)); mem.data=nullptr;
        const auto t6=Clock::now();
        stats->pack_ms=elapsed(t0,t1);
        stats->alloc_ms=elapsed(t1,t2);
        stats->upload_ms=elapsed(t2,t3);
        stats->launch_sync_ms=elapsed(t3,t4);
        stats->download_ms=elapsed(t4,t5);
        stats->release_ms=elapsed(t5,t6);
        return 0;
    } catch(const std::exception& e) {
        snprintf(error_buf,sizeof(error_buf),"%s",e.what());
        return -1;
    }
}
