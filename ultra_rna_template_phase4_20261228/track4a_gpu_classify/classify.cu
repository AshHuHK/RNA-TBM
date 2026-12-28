// Device-resident, exact full-evidence classification. Never calls ua_run.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include "common4.h"
namespace {
using Byte=unsigned char;
struct UaPair {int query,target,n,m;float scale;};
#include "warp4.cuh"
constexpr int widths[]={1,2,4,8,16,24};
constexpr size_t MiB=1ULL<<20, InputBytes=64*MiB, SlotBytes=1536*MiB;
thread_local std::string errmsg;
#define CU(x) do{cudaError_t err=(x); if(err!=cudaSuccess) throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(err));}while(0)
void need(bool x,const char* msg){if(!x)throw std::invalid_argument(msg);}
struct Bank {
    const double *geom,*blocks,*pairs;
    const Byte *valid,*direct;
    const Row *row;
};
struct Work {
    Packet* query; Task *jobs; float *sp,*orig,*sc,*scores;
    int *map,*last;
    Byte *state,*history,*stem_path;
    double *tmp;
    int16_t *ret;
    int nt,max_blocks;
};
__global__ void corridor(Bank db,Work w) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=w.nt)return;
    const Task job=w.jobs[i];
    const Packet &s=*w.query;
    const Row t=db.row[job.p.query];
    const int n=s.nb,m=t.nb;
    if(n==0||m==0)return;
    double *prev=w.tmp+size_t(i)*2*(w.max_blocks+1),*cur=prev+w.max_blocks+1;
    Byte *path=w.stem_path+size_t(i)*n*w.max_blocks;
    for(int k=0;k<=m;++k)prev[k]=cur[k]=0.;
    for(int a=0;a<n;++a) {
        const double *u=s.blocks+5*a;
        for(int b=0;b<m;++b) {
            const double *v=db.blocks+t.b+5*b;
            const double lens=fmin(u[0],v[0])/fmax(u[0],v[0]);
            const double spans=fmin(u[1],v[1])/fmax(u[1],v[1]);
            const double pos=fmax(0.,1.-2.*fabs(u[2]-v[2]));
            const double score=u[3]*(0.45*lens+0.30*spans+0.25*pos)*fmin(u[0],v[0]);
            const double diag=prev[b]+score,up=prev[b+1],left=cur[b];
            Byte &p=path[a*m+b];
            if(diag>=up && diag>=left && score>1.){cur[b+1]=diag;p=1;}
            else if(up>=left){cur[b+1]=up;p=2;}
            else{cur[b+1]=left;p=3;}
        }
        double* h=prev;prev=cur;cur=h;
    }
    float* c=w.sc+job.matrix;
    int a=n,b=m;
    while(a>0&&b>0) {
        Byte tag=path[(a-1)*m+b-1];
        if(tag==2){--a;continue;}
        if(tag==3){--b;continue;}
        const double* u=s.blocks+5*(--a);
        const double* v=db.blocks+t.b+5*(--b);
        const int nq=int(u[0]),nt=int(v[0]);
        const double wt=fmin(1.,u[3]);
        for(int k=0;k<nq;++k) {
            const int kt=nq>1?__double2int_rn(double(k*(nt-1))/double(nq-1)):0;
            const double *qp=s.pairs+3*(int(u[4])+k),*tp=db.pairs+t.p+3*(int(v[4])+kt);
            for(int d=-2;d<=2;++d) {
                const double val=wt*qp[2]*s.gauss[d+2];
                for(int j=0;j<2;++j) {
                    const int col=int(tp[j])+d;
                    if(col>=0&&col<t.m) {
                        float &x=c[int(qp[j])*t.m+col];
                        x=float(double(x)<val?val:double(x));
                    }
                }
            }
        }
    }
}
__global__ void original(Work w){
    const Task t=w.jobs[blockIdx.x];
    const int size=t.p.n*t.p.m;
    for(int k=threadIdx.x+blockIdx.y*blockDim.x;k<size;k+=blockDim.x*gridDim.y)
        w.orig[t.matrix+k]=__fadd_rn(w.sp[t.p.target+k],__fmul_rn(w.query->wc,w.sc[t.matrix+k]));
}
__global__ void settle(Bank db,Work w,int wave){
    int ix=blockDim.x*blockIdx.x+threadIdx.x;
    if(ix>=w.nt)return;
    const Task t=w.jobs[ix];
    Byte &why=w.state[t.out];
    if(why)return;
    if(wave==2){why=5;return;}
    const Packet &q=*w.query;
    if(!q.ne){why=1;return;}
    const Row r=db.row[t.p.query];
    int *old=w.last+size_t(t.out)*q.ne;
    bool any=false,fixed=(wave==1);
    for(int e=0;e<q.ne;++e) {
        int v=w.map[t.map+q.b[e]];
        v=(v>=0&&v<r.m&&db.valid[r.v+v])?v:-1;
        any|=v>=0;
        if(wave)fixed&=(v==old[e]);
        old[e]=v;
    }
    if(!any)why=wave?3:2;
    else if(fixed)why=4;
}
__global__ void scatter(Bank db,Work w) {
    const Task t=w.jobs[blockIdx.x];
    if(w.state[t.out])return;
    const Packet &q=*w.query;
    const Row r=db.row[t.p.query];
    int *old=w.last+size_t(t.out)*q.ne;
    // A destination column has one writer. Edges, including duplicates,
    // are visited in the CPU query's original directed order.
    for(int j=threadIdx.x;j<t.p.m;j+=blockDim.x){
        for(int e=0;e<q.ne;++e) {
            const int v=old[e];
            if(v<0)continue;
            float &x=w.sc[t.matrix+q.a[e]*t.p.m+j];
            x=__fadd_rn(x,__double2float_rn(__dmul_rn(double(q.wt[e]),db.geom[r.g+size_t(v)*t.p.m+j])));
        }
    }
}
__global__ void narrow(Work w){
    Task t=w.jobs[blockIdx.x];
    for(int i=threadIdx.x;i<t.p.n;i+=blockDim.x) {
        int v=w.map[t.map+i];
        w.ret[t.map+i]=(v>=-1&&v<t.p.m&&v<=32767)?int16_t(v):int16_t(-2);
    }
}
template<int K>
void wave_dp(Work w,const float* input,int start,int n,bool reverse) {
    if(!n)return;
    if(reverse)backtrack<K><<<(n+127)/128,128>>>(w.jobs+start,n,w.history,w.map,w.state);
    else advance<K,1,true><<<(n+WPB-1)/WPB,WPB*W>>>(w.jobs+start,n,input,w.scores,w.history,w.state);
    CU(cudaGetLastError());
}
struct Arena {
    Byte *data=nullptr; size_t used=0;
    template<typename T>T* get(size_t n) {
        size_t pos=(used+255)&~size_t(255);
        need(pos<=SlotBytes && n<=(SlotBytes-pos)/sizeof(T),"slot overflow");
        used=pos+n*sizeof(T);
        return reinterpret_cast<T*>(data+pos);
    }
};
struct Device {
    void* resident[6]={};
    Bank bank{};
    std::vector<Row> rows;
    Byte *slots[2]={};
    Byte *pinned=nullptr;
    size_t bytes=0;
    unsigned int next=0;
    cudaEvent_t ev[4]={};
    void setup(int count,const void* const* data,const size_t* sizes){
        need(count>0&&count<=7695&&sizes[5]==sizeof(Row)*count,"bad row descriptor table");
        int dev=-1; CU(cudaGetDevice(&dev));need(dev==0,"wrong device");
        cudaDeviceProp prop{};CU(cudaGetDeviceProperties(&prop,dev));
        need(prop.major==8&&prop.minor==9,"expected sm_89");
        const Row* rr=(const Row*)data[5];
        rows.assign(rr,rr+count);
        for(const auto &r:rows) {
            need(r.m>=1&&r.m<=768&&r.nb>=0&&r.nb<=MAXB&&r.g>=0&&r.v>=0&&r.b>=0&&r.p>=0,"bad cache row");
            need(size_t(r.g+r.m*r.m)<=sizes[0]/8&&size_t(r.b+5*r.nb)<=sizes[1]/8&&
                size_t(r.p)<=sizes[2]/8&&size_t(r.v+r.m)<=sizes[3]&&sizes[3]==sizes[4],"bad asset range");
        }
        for(int i=0;i<6;++i) {
            bytes+=sizes[i];
            need(bytes<751619276,"oversize assets");
            CU(cudaMalloc(&resident[i],std::max(size_t(8),sizes[i])));
            if(sizes[i])CU(cudaMemcpy(resident[i],data[i],sizes[i],cudaMemcpyHostToDevice));
        }
        bank={(const double*)resident[0],(const double*)resident[1],(const double*)resident[2],
              (const Byte*)resident[3],(const Byte*)resident[4],(const Row*)resident[5]};
        for(auto &p:slots) CU(cudaMalloc(&p,SlotBytes));
        CU(cudaHostAlloc(&pinned,2*InputBytes,cudaHostAllocDefault));
        for(auto &e:ev)CU(cudaEventCreate(&e));
    }
    ~Device(){
        for(auto e:ev)if(e)cudaEventDestroy(e);
        for(auto p:slots)if(p)cudaFree(p);
        if(pinned)cudaFreeHost(pinned);
        for(auto p:resident)if(p)cudaFree(p);
    }
    void execute(const Packet &p,const float* src,int16_t* out,Audit* audit,Metric& info,size_t limit){
        info={};
        need(src&&out&&p.n>=1&&p.n<=8192&&p.count>0&&p.count<=MAXC&&p.nsp>0&&
             size_t(p.nsp)*4+sizeof(Packet)+MAXC*sizeof(Task)<=InputBytes,"invalid sp bank");
        need(p.nb>=0&&p.nb<=MAXB&&p.np>=0&&p.np<=MAXP&&p.ne>=0&&p.ne<=MAXE,"invalid query spans");
        need(std::isfinite(p.wc)&&limit>=1&&limit<=SlotBytes,"invalid scale or slot limit");
        for(int i=0;i<p.count;++i) {
            int row=p.row[i];need(row>=0&&size_t(row)<rows.size(),"row not authorized");
            need(p.off[i]>=0&&int64_t(p.off[i])+p.n*rows[row].m<=p.nsp,"sp out of bounds");
        }
        for(int i=0;i<p.ne;++i)need(p.a[i]>=0&&p.a[i]<p.n&&p.b[i]>=0&&p.b[i]<p.n&&std::isfinite(p.wt[i]),"bad edge");
        for(int i=0;i<p.nb;++i){
            const double *b=p.blocks+5*i;
            need(b[0]>=1&&b[0]<=MAXP&&b[4]>=0&&b[4]+b[0]<=p.np,"bad stem offset");
        }
        for(int i=0;i<p.np;++i)for(int k=0;k<2;++k)need(p.pairs[3*i+k]>=0&&p.pairs[3*i+k]<p.n,"bad stem endpoint");
        const int slot=next++&1;
        Arena arena{slots[slot]};
        Work w{};
        w.query=arena.get<Packet>(1);
        w.sp=arena.get<float>(p.nsp);
        w.jobs=arena.get<Task>(p.count);
        const size_t joboff=(Byte*)w.jobs-arena.data;
        Byte* input=pinned+slot*InputBytes;
        memcpy(input,&p,sizeof(Packet));
        memcpy(input+((Byte*)w.sp-arena.data),src,p.nsp*4);
        info.sp=size_t(p.nsp)*4;
        info.assets=bytes;
        info.dev=2*SlotBytes+bytes;
        const size_t header=arena.used;
        const int N=p.count;
        int first=0;
        size_t allcells=0;
        for(int i=0;i<N;++i)allcells+=size_t(p.n)*rows[p.row[i]].m;
        info.cells=allcells;
        size_t basecell=0;
        while(first<N){
            ++info.parts;
            size_t cells=0,hist=0;
            int size=0,mx=0;
            int nb[6]={},starts[6]={},cur[6]={};
            auto bucket=[](int m){int g=0;while(m>32*widths[g])++g;return g;};
            for(int i=first;i<N;++i){
                const Row&r=rows[p.row[i]];
                int g=bucket(r.m),q=i-first+1;
                size_t nc=cells+p.n*r.m,nh=hist+size_t(p.n+31)*32*widths[g];
                int mb=std::max(mx,(int)r.nb);
                size_t req=header+4096+nc*8+nh+size_t(q)*(6*p.n+4*p.ne+5+16*(mb+1)+p.nb*mb);
                if(req>limit)break;
                mx=mb;++nb[g];++size;cells=nc;hist=nh;
            }
            need(size>0,"one complete chain exceeds slot limit");
            w.nt=size;w.max_blocks=mx;
            arena.used=header;
            w.orig=arena.get<float>(cells);
            w.sc=arena.get<float>(cells);
            w.map=arena.get<int>(size*p.n);
            w.ret=arena.get<int16_t>(size*p.n);
            w.scores=arena.get<float>(size);
            w.last=arena.get<int>(size_t(size)*p.ne);
            w.state=arena.get<Byte>(size);
            w.history=arena.get<Byte>(hist);
            w.stem_path=arena.get<Byte>(size_t(size)*p.nb*mx);
            w.tmp=arena.get<double>(size_t(size)*2*(mx+1));
            info.slot_used=std::max(info.slot_used,uint64_t(arena.used));
            size_t h=0,c=0;
            for(int g=1;g<6;++g)cur[g]=starts[g]=starts[g-1]+nb[g-1];
            auto jobs=(Task*)(input+joboff);
            for(int i=0;i<size;++i){
                int id=first+i,row=p.row[id],m=rows[row].m;
                int g=bucket(m);
                jobs[cur[g]++]={{row,p.off[id],p.n,m,1.f},i,i*p.n,h,c};
                h+=size_t(p.n+31)*32*widths[g];c+=size_t(p.n)*m;
            }
            CU(cudaEventRecord(ev[0]));
            size_t begin=first?joboff:0,len=joboff+size*sizeof(Task)-begin;
            CU(cudaMemcpyAsync(arena.data+begin,input+begin,len,cudaMemcpyHostToDevice));
            info.meta+=len-(first?0:info.sp);
            CU(cudaEventRecord(ev[1]));
            CU(cudaMemsetAsync(w.state,0,size));
            CU(cudaMemsetAsync(w.sc,0,cells*4));
            corridor<<<(size+63)/64,64>>>(bank,w);CU(cudaGetLastError());
            if(audit)CU(cudaMemcpy(audit->mat+basecell,w.sc,cells*4,cudaMemcpyDeviceToHost));
            original<<<dim3(size,8),256>>>(w);CU(cudaGetLastError());
            for(int pass=0;pass<3;++pass) {
                const float* matrix=w.orig;
                if(pass>0){
                    CU(cudaMemcpyAsync(w.sc,w.orig,cells*4,cudaMemcpyDeviceToDevice));
                    scatter<<<size,128>>>(bank,w);CU(cudaGetLastError());
                    matrix=w.sc;
                }
                for(int rev=0;rev<2;++rev){
                    #define STAGE(I,K) wave_dp<K>(w,matrix,starts[I],nb[I],rev!=0)
                    STAGE(0,1);STAGE(1,2);STAGE(2,4);STAGE(3,8);STAGE(4,16);STAGE(5,24);
                    #undef STAGE
                }
                settle<<<(size+127)/128,128>>>(bank,w,pass);CU(cudaGetLastError());
                if(audit){
                    CU(cudaMemcpy(audit->mat+(pass+1)*allcells+basecell,matrix,cells*4,cudaMemcpyDeviceToHost));
                    size_t k=size_t(pass)*N+first;
                    CU(cudaMemcpy(audit->paths+k*p.n,w.map,size*p.n*4,cudaMemcpyDeviceToHost));
                    CU(cudaMemcpy(audit->scores+k,w.scores,size*4,cudaMemcpyDeviceToHost));
                    CU(cudaMemcpy(audit->status+k,w.state,size,cudaMemcpyDeviceToHost));
                }
            }
            narrow<<<size,128>>>(w);CU(cudaGetLastError());
            CU(cudaEventRecord(ev[2]));
            CU(cudaMemcpy(out+first*p.n,w.ret,size_t(size)*p.n*2,cudaMemcpyDeviceToHost));
            CU(cudaEventRecord(ev[3]));CU(cudaEventSynchronize(ev[3]));
            info.returned+=size_t(size)*p.n*2;
            float ms;
            CU(cudaEventElapsedTime(&ms,ev[0],ev[1]));info.h2d+=ms;
            CU(cudaEventElapsedTime(&ms,ev[1],ev[2]));info.compute+=ms;
            CU(cudaEventElapsedTime(&ms,ev[2],ev[3]));info.d2h+=ms;
            basecell+=cells;first+=size;
        }
        size_t avail,total;CU(cudaMemGetInfo(&avail,&total));info.hi=total-avail;
    }
};
}
extern "C" const char *gpu4_error(){return errmsg.c_str();}
extern "C" void* gpu4_open(int count,const void* const* data,const size_t* sizes,size_t packet_size){
    Device *d=nullptr;
    try{
        need(packet_size==sizeof(Packet),"incompatible ABI");
        d=new Device;
        d->setup(count,data,sizes);
        return d;
    }catch(const std::exception& e){errmsg=e.what();delete d;return nullptr;}
}
extern "C" void gpu4_close(void *ctx){delete (Device*)ctx;}
extern "C" int gpu4_run(void *ctx,const Packet *p,const float *sp,int16_t *out,Audit *audit,Metric* info,uint64_t limit){
    try{
        need(ctx&&p&&info,"bad context");
        ((Device*)ctx)->execute(*p,sp,out,audit,*info,limit);
        return 0;
    }catch(const std::exception& e){errmsg=e.what();return -1;}
}
