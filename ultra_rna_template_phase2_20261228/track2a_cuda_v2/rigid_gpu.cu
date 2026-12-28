// Separate DSO to keep the affine API standalone. This compiles the very same
// warp kernels and memory context as the independently measured DP runner.
#include "ultra_affine_v2.cu"
#include "rigid_math.h"
using namespace fit;

namespace {
__global__ void get_fit(int count,const Point *q,const Point *t,const int *off,Pose *out,int *statuses){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int a=off[i],n=off[i+1]-a;
    statuses[i]=fit_pose({q+a,t+a,nullptr,n,n,1},out[i]);
}

__global__ void seed_pose(int count,const Task *tasks,int seed,const Point *bank,
                          Pose *poses,Result *results){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    Task task=tasks[i];
    const UaPair p=task.p;
    Pose a;
    auto& r=results[task.out];
    if(!seed) r.det_error=r.orthogonal_error=0.;
    r.status[seed]=uint8_t(initial(bank+task.matrix,bank+p.target,p.n,p.m,seed,a));
    audit_rotation(r,a);
    poses[i]=a;
}
__global__ void transform_all(int count,const Task *tasks,Point *bank,const Pose *poses){
    int i=blockIdx.x*WPB+threadIdx.x/W;
    if(i>=count)return;
    Task task=tasks[i];
    Pose p=poses[i];
    const Point *src=bank+task.matrix;
    Point *dst=bank+task.p.query;
    for(int r=threadIdx.x%W;r<task.p.n;r+=W) dst[r]=transformed(src[r],p);
}
__global__ void refit_all(int count,const Task *tasks,const Point *bank,const int *maps,
                          const float *score,int step,Pose *poses,Result *results,int *winners){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    Task task=tasks[i];
    UaPair a=task.p;
    Pose p=poses[i];
    refine({bank+task.matrix,bank+a.target,maps+task.map,a.n,a.m,0},step,a.scale,p,
           score[task.out],results[task.out],winners+task.map);
    poses[i]=p;
}
} // namespace

// Probe retains a supplied previous pose if the fit is ill-conditioned.
extern "C" int fit_gpu(void *raw,int count,const Point *q,const Point *t,const int *off,
                       Pose *out,int *statuses){
    return checked([&](){
        Context& c=*static_cast<Context*>(raw);Stats s={};
        require(count>0 && off[0]==0 && off[count]>=0,"bad fit batch");
        size_t buf=sizeof(Point)*off[count], stride=padded(buf);
        size_t k0=2*stride, p0=k0+padded(sizeof(int)*(count+1)), s0=p0+padded(count*sizeof(Pose));
        c.resize(s0+sizeof(int)*count,0,s);
        auto *a=reinterpret_cast<Point*>(c.dev);
        auto *b=reinterpret_cast<Point*>(c.dev+stride);
        auto *o=reinterpret_cast<int*>(c.dev+k0);
        auto *w=reinterpret_cast<Pose*>(c.dev+p0);
        auto *d=reinterpret_cast<int*>(c.dev+s0);
        CHECK(cudaMemcpy(a,q,buf,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(b,t,buf,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(o,off,sizeof(int)*(count+1),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(w,out,sizeof(Pose)*count,cudaMemcpyHostToDevice));
        get_fit<<<(count+63)/64,64>>>(count,a,b,o,w,d);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(out,w,sizeof(Pose)*count,cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(statuses,d,sizeof(int)*count,cudaMemcpyDeviceToHost));
    });
}
extern "C" int geom_gpu(void *raw,int bases,const Point *bank,int count,
                        const UaPair *pairs,Result **results,int **paths,int *history,Stats *stats){
    return checked([&](){
        const auto start=Clock::now();
        require(raw && bank && pairs && stats && results && paths && bases>0 &&
                count>0 && count<1000000,"malformed geometry batch");
        Context& c=*static_cast<Context*>(raw);
        Stats& s=*stats;s={};
        Index ix;
        size_t nm=0,trace=0;
        for(int i=0;i<count;++i){
            UaPair a=pairs[i];
            int b=bucket(a.m);
            require(a.n>=3 && a.m>=3 && a.n<=8192 && b<groups && a.query>=0 &&
                    a.target>=0 && a.query<=bases-a.n && a.target<=bases-a.m &&
                    std::isfinite(a.scale) && a.scale>0,"bad 3D descriptor");
            ++ix.size[b];nm+=a.n;trace+=size_t(a.n+W-1)*W*width[b];
        }
        require(nm+bases<=INT32_MAX,"oversized 3D coordinate bank");
        for(int b=1;b<groups;++b)ix.base[b]=ix.base[b-1]+ix.size[b-1];
        Index cursor=ix;
        c.packed.resize(count);
        size_t offset=0,moff=0;
        for(int i=0;i<count;++i){
            UaPair p=pairs[i];
            int b=bucket(p.m);
            // Preserve original coordinates. Redirect DP only to the current
            // transformed point array. The task uses its matrix field as source.
            const uint64_t src=p.query;
            p.query=int(bases+moff);
            c.packed[cursor.base[b]++]={p,i,int(moff),offset,src};
            offset+=size_t(p.n+W-1)*W*width[b];moff+=p.n;
        }
        const size_t bank_b=bases*sizeof(Point), task_b=count*sizeof(Task);
        const size_t map_b=nm*sizeof(int), res_b=count*sizeof(Result);
        size_t task_off=padded((bases+nm)*sizeof(Point));
        size_t pose_off=task_off+padded(task_b), r_off=pose_off+padded(count*sizeof(Pose));
        size_t win_off=r_off+padded(res_b), sc_off=win_off+padded(map_b);
        size_t map_off=sc_off+padded(count*sizeof(float)), hist_off=map_off+padded(map_b);
        auto t=Clock::now();
        c.resize(hist_off+trace,padded(res_b)+map_b,s);
        s.alloc_ms=elapsed(t,Clock::now());
        auto *points=reinterpret_cast<Point*>(c.dev);
        auto *jobs=reinterpret_cast<Task*>(c.dev+task_off);
        auto *poses=reinterpret_cast<Pose*>(c.dev+pose_off);
        auto *result=reinterpret_cast<Result*>(c.dev+r_off);
        auto *win=reinterpret_cast<int*>(c.dev+win_off);
        auto *scores=reinterpret_cast<float*>(c.dev+sc_off);
        auto *maps=reinterpret_cast<int*>(c.dev+map_off);
        auto *hist=c.dev+hist_off;
        t=Clock::now();
        CHECK(cudaMemcpy(points,bank,bank_b,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(jobs,c.packed.data(),task_b,cudaMemcpyHostToDevice));
        s.upload_ms=elapsed(t,Clock::now());
        s.transferred=bank_b+task_b;s.chunks=1;
        t=Clock::now();
        CHECK(cudaEventRecord(c.ev[0]));
        for(int seed=0;seed<POSES;seed++){
            seed_pose<<<(count+63)/64,64>>>(count,jobs,seed,points,poses,result);
            CHECK(cudaGetLastError());
            for(int i=0;i<STEPS;i++){
                int step=seed*STEPS+i;
                transform_all<<<(count+WPB-1)/WPB,WPB*W>>>(count,jobs,points,poses);
                CHECK(cudaGetLastError());
                wave(2,true,false,ix,jobs,points,scores,maps,hist);
                wave(2,true,true,ix,jobs,points,scores,maps,hist);
                refit_all<<<(count+63)/64,64>>>(count,jobs,points,maps,scores,step,poses,result,win);
                CHECK(cudaGetLastError());
                if(history)CHECK(cudaMemcpy(history+size_t(step)*nm,maps,map_b,cudaMemcpyDeviceToHost));
            }
        }
        CHECK(cudaEventRecord(c.ev[1]));
        CHECK(cudaDeviceSynchronize());
        s.exec_ms=elapsed(t,Clock::now());
        *results=reinterpret_cast<Result*>(c.host);
        *paths=reinterpret_cast<int*>(c.host+padded(res_b));
        t=Clock::now();
        CHECK(cudaMemcpy(*results,result,res_b,cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(*paths,win,map_b,cudaMemcpyDeviceToHost));
        s.download_ms=elapsed(t,Clock::now());
        s.forward_ms=event_ms(c.ev[0],c.ev[1]);
        size_t avail,total;
        CHECK(cudaMemGetInfo(&avail,&total));s.used=total-avail;
        s.host_ms=elapsed(start,Clock::now())-s.exec_ms-s.alloc_ms-s.upload_ms-s.download_ms;
    });
}
