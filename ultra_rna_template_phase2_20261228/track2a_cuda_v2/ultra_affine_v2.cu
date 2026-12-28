// Global affine alignment, one warp per pair. Compatible with frozen scalar affine_ref.so.
// All recurrence operations are binary32. No approximate divisions or reassociation.
#include "ultra_affine_v2.h"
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
    uint64_t history, matrix;
};
static_assert(sizeof(Task)==48 && sizeof(UaPair)==20, "ABI");
__device__ __forceinline__ float border(int steps) {
    return steps ? -OPEN - EXT * (steps-1) : 0.f;
}

// Cells for a warp step are contiguous. For a cell (i,j), using zero-based
// indices, its step is i+floor(j/K). Extra columns are only downstream of
// the real columns. There is no path from the padding into a valid cell.
template<int K, int Mode, bool Trace>
__global__ void advance(const Task *__restrict__ jobs, int count,
                        const void *__restrict__ bank, float *__restrict__ scores,
                        unsigned char *__restrict__ history) {
    constexpr bool XYZ = Mode==2;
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
        else if constexpr(Mode==0) y[r] = seq[col];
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
        else if constexpr(Mode==0) x=seq[task.p.query+i];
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
            } else if constexpr(Mode==1) {
                const uint64_t at=task.matrix+uint64_t(i)*m+min(start+r,m-1);
                s=static_cast<const float*>(bank)[at];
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
        if (mode==0) {if(trace) RUN(0,true); else RUN(0,false);}
        else if(mode==1){if(trace) RUN(1,true); else RUN(1,false);}
        else {if(trace) RUN(2,true); else RUN(2,false);}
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

void require(bool valid,const char *why) {
    if(!valid) throw std::invalid_argument(why);
}
template<class F> int checked(F f) {
    try {f(); return 0;}
    catch(const std::exception& ex) {snprintf(error_buf,sizeof error_buf,"%s",ex.what());return -1;}
}

struct Context {
    bool pinned=false;
    void *registered=nullptr;
    unsigned char *dev=nullptr, *host=nullptr;
    size_t cap=0,hcap=0;
    cudaEvent_t ev[4]={};
    std::vector<Task> packed;
    std::vector<int> map_offset;
    void init(bool pin) {
        pinned=pin;
        CHECK(cudaSetDevice(0));
        for(auto &e:ev) CHECK(cudaEventCreate(&e));
    }
    void freeHost() {
        if(!host)return;
        if(pinned) cudaFreeHost(host); else free(host);
        host=nullptr; hcap=0;
    }
    void resize(size_t gpu,size_t cpu,Stats& s) {
        require(gpu<=uint64_t(12)<<30 && cpu<=uint64_t(2)<<30,"batch exceeds context budget");
        if(cpu>hcap) {
            freeHost();
            if(pinned) {CHECK(cudaHostAlloc(&host,cpu,cudaHostAllocDefault));}
            else {host=(unsigned char*)malloc(cpu);if(!host)throw std::bad_alloc();}
            memset(host,0,cpu); // touch pages only when growing
            hcap=cpu; ++s.grows;
        }
        if(gpu>cap) {
            if(dev) {CHECK(cudaFree(dev));dev=nullptr;cap=0;}
            CHECK(cudaMalloc(&dev,gpu));
            cap=gpu; ++s.grows;
        }
        s.device=cap;s.host=hcap;
    }
    ~Context() {
        if(registered) cudaHostUnregister(registered);
        freeHost();
        if(dev)cudaFree(dev);
        for(auto e:ev)if(e)cudaEventDestroy(e);
    }
};
__global__ void check_floats(const float *src, uint64_t n, int *bad) {
    for(uint64_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        if(!isfinite(src[i])) {atomicExch(bad,1);break;}
    }
}
void wave(int mode, bool trace,bool reverse,Index ix,Task *jobs,void *bank,
          float *scores,int *maps,unsigned char *history){
    #define LAUNCH(b,k) launch<k>(mode,trace,reverse,ix.size[b],jobs+ix.base[b],bank,scores,maps,history)
    LAUNCH(0,1);LAUNCH(1,2);LAUNCH(2,4);LAUNCH(3,8);LAUNCH(4,16);LAUNCH(5,24);
    #undef LAUNCH
}
float event_ms(cudaEvent_t a,cudaEvent_t b) {
    float ms=0;
    CHECK(cudaEventElapsedTime(&ms,a,b));return ms;
}

extern "C" float ua_wide(int,int,int,const char*,const char*,const float*,const float*,float,float,float,int*);

void run(Context& c,int mode,bool trace,int count,int64_t bases,const void *bank,
         const UaPair *pairs,const int64_t *off,const int *ns,const int *ms,
         uint64_t limit,float **scores,int **maps,Stats& s) {
    const auto tstart=Clock::now();
    s={};
    require(mode>=0 && mode<=2 && count>0 && count<=10000000 && bases>0 && bank && scores && maps,
            "invalid mode or empty/oversized batch");
    if(mode==1) require(ns && ms && off && !off[0] && off[count]==bases && bases<=INT64_MAX/4,
                        "invalid matrix offsets");
    else require(pairs && bases<=INT32_MAX,"invalid flat bank");
    if(!limit) limit=uint64_t(5)<<30;
    require(limit<=(uint64_t(10)<<30),"device chunk budget too large");
    auto pairAt=[&](int i)->UaPair {
        return mode==1 ? UaPair{0,0,ns[i],ms[i],1.f}:pairs[i];
    };
    size_t nmap=0;
    c.map_offset.resize(count+1);
    for(int i=0;i<count;++i) {
        UaPair p=pairAt(i);
        require(p.n>=1 && p.m>=1 && p.n<=8192 && p.m<=1048576,"length out of bounds");
        if(mode==1) {
            require(off[i]>=0 && off[i+1]>off[i] && off[i+1]<=bases &&
                    off[i+1]-off[i]==int64_t(p.n)*p.m,"matrix extent mismatch");
            if(p.m>768) require(int64_t(p.n)*p.m<=INT32_MAX,"oversized wide fallback");
        } else {
            require(p.m<=768 && p.query>=0 && p.target>=0 && p.query<=bases-p.n &&
                    p.target<=bases-p.m,"invalid query/template offset or width");
            require(mode!=2 || (std::isfinite(p.scale) && p.scale>0),"invalid geometry scale");
        }
        c.map_offset[i]=int(nmap);
        if(trace) nmap+=p.n;
        require(nmap<=INT32_MAX,"map overflow");
    }
    c.map_offset[count]=int(nmap);
    auto allocated=Clock::now();
    size_t score_bytes=padded(sizeof(float)*count);
    c.resize(0,score_bytes+sizeof(int)*nmap,s);
    *scores=reinterpret_cast<float*>(c.host);
    *maps=trace?reinterpret_cast<int*>(c.host+score_bytes):nullptr;
    s.alloc_ms+=elapsed(allocated,Clock::now());
    int first=0;
    while(first<count){
        if(mode==1 && ms[first]>768) {
            auto x=static_cast<const float*>(bank)+off[first];
            for(int64_t k=0;k<off[first+1]-off[first];k++)
                require(std::isfinite(x[k]),"nonfinite mode 1 matrix");
            (*scores)[first]=ua_wide(1,ns[first],ms[first],nullptr,nullptr,x,nullptr,1.f,8.f,.4f,
                                    trace?*maps+c.map_offset[first]:nullptr);
            ++first;++s.fallbacks;
            continue;
        }
        Index ix;
        int stop=first;
        size_t hist=0,data_b=0,map_b=0;
        while(stop<count) {
            UaPair p=pairAt(stop);
            int b=bucket(p.m);
            if(b==groups)break;
            size_t h=hist+(trace?size_t(p.n+W-1)*W*width[b]:0);
            size_t db=mode==1 ? size_t(off[stop+1]-off[first])*4:
                              size_t(bases)*(mode==2?sizeof(float3):1);
            size_t mb=sizeof(int)*size_t(c.map_offset[stop+1]-c.map_offset[first]);
            size_t required=h+db+mb+(sizeof(Task)+sizeof(float))*size_t(stop-first+1)+2048;
            if (required>limit && stop>first)break;
            require(required<=(uint64_t(11)<<30),"matrix exceeds device allocation budget");
            ++ix.size[b];hist=h;data_b=db;map_b=mb;++stop;
        }
        require(stop>first,"unsupported target width");
        const int size=stop-first;
        const size_t bytes=sizeof(Task)*size;
        for(int b=1;b<groups;++b)ix.base[b]=ix.base[b-1]+ix.size[b-1];
        Index cur=ix;
        c.packed.resize(size);
        size_t history=0;
        for(int i=first;i<stop;i++) {
            UaPair p=pairAt(i);
            int g=bucket(p.m);
            c.packed[cur.base[g]++]={p,i-first,c.map_offset[i]-c.map_offset[first],
                                    history,mode==1?uint64_t(off[i]-off[first]):0};
            if(trace)history+=size_t(p.n+W-1)*W*width[g];
        }
        size_t j0=padded(data_b),s0=j0+padded(bytes),m0=s0+padded(sizeof(float)*size);
        size_t h0=m0+padded(map_b),err=h0+padded(hist);
        auto t=Clock::now();
        c.resize(err+256,0,s);
        s.alloc_ms+=elapsed(t,Clock::now());
        auto *jobs=reinterpret_cast<Task*>(c.dev+j0);
        auto *dscore=reinterpret_cast<float*>(c.dev+s0);
        auto *dmap=reinterpret_cast<int*>(c.dev+m0);
        auto *bad=reinterpret_cast<int*>(c.dev+err);
        const auto *source=static_cast<const unsigned char*>(bank)+(mode==1?4*off[first]:0);
        t=Clock::now();
        CHECK(cudaMemcpy(c.dev,source,data_b,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(jobs,c.packed.data(),bytes,cudaMemcpyHostToDevice));
        s.transferred+=data_b+bytes;
        s.upload_ms+=elapsed(t,Clock::now());
        t=Clock::now();
        CHECK(cudaEventRecord(c.ev[0]));
        if(mode==1) {
            CHECK(cudaMemset(bad,0,sizeof(int)));
            check_floats<<<std::min<size_t>(4096,(data_b/4+255)/256),256>>>
                (reinterpret_cast<float*>(c.dev),data_b/4,bad);
            CHECK(cudaGetLastError());
            int flag;
            CHECK(cudaMemcpy(&flag,bad,sizeof(flag),cudaMemcpyDeviceToHost));
            require(!flag,"nonfinite mode 1 matrix");
        }
        CHECK(cudaEventRecord(c.ev[1]));
        wave(mode,trace,false,ix,jobs,c.dev,dscore,dmap,c.dev+h0);
        CHECK(cudaEventRecord(c.ev[2]));
        if(trace)wave(mode,true,true,ix,jobs,c.dev,dscore,dmap,c.dev+h0);
        CHECK(cudaEventRecord(c.ev[3]));
        CHECK(cudaDeviceSynchronize());
        s.exec_ms+=elapsed(t,Clock::now());
        t=Clock::now();
        CHECK(cudaMemcpy(*scores+first,dscore,sizeof(float)*size,cudaMemcpyDeviceToHost));
        if(trace)CHECK(cudaMemcpy(*maps+c.map_offset[first],dmap,map_b,cudaMemcpyDeviceToHost));
        s.download_ms+=elapsed(t,Clock::now());
        s.check_ms+=event_ms(c.ev[0],c.ev[1]);
        s.forward_ms+=event_ms(c.ev[1],c.ev[2]);
        if(trace)s.traceback_ms+=event_ms(c.ev[2],c.ev[3]);
        ++s.chunks;
        first=stop;
    }
    size_t avail,total;
    CHECK(cudaMemGetInfo(&avail,&total));
    s.used=total-avail;
    s.host_ms=elapsed(tstart,Clock::now())-s.upload_ms-s.download_ms-s.alloc_ms-s.exec_ms;
}
} // namespace
extern "C" const char *ua_error(){return error_buf;}
extern "C" void *ua_create(int pinned) {
    Context *c=nullptr;
    if(checked([&](){c=new Context;c->init(pinned!=0);})) {delete c;return nullptr;}
    return c;
}
extern "C" int ua_destroy(void *context) {delete static_cast<Context*>(context);return 0;}
extern "C" int ua_run(void *context,int mode,int trace,int count,int64_t bases,const void *bank,
                      const UaPair *pairs,const int64_t *off,const int *ns,const int *ms,
                      uint64_t limit,float **scores,int **maps,Stats *s){
    return checked([&](){
        require(context && s,"null context/stats");
        run(*static_cast<Context*>(context),mode,trace,count,bases,bank,pairs,off,ns,ms,
            limit,scores,maps,*s);
    });
}

extern "C" int ua_register(void *raw,void *data,uint64_t bytes){
    return checked([&](){
        require(raw && bytes<=(uint64_t(2)<<30),"bad registration size");
        auto &c=*static_cast<Context*>(raw);
        if(c.registered) {CHECK(cudaHostUnregister(c.registered));c.registered=nullptr;}
        if(bytes) {
            require(data,"null host input");
            CHECK(cudaHostRegister(data,bytes,cudaHostRegisterDefault));
            c.registered=data;
        }
    });
}
