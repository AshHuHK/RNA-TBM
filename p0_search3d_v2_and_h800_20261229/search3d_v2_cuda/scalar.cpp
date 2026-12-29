#include "rigid_math.h"
#include <vector>
#include <cstring>
#include <algorithm>
using namespace fit;

extern "C" float affine(int,int,int,const char*,const char*,const float*,const float*,float,float,float,int*);
extern "C" int fit_cpu(int count,const Point *q,const Point *t,const int *off,
                       Pose *out,int *statuses){
    for(int i=0;i<count;++i){
        int a=off[i],n=off[i+1]-a;
        statuses[i]=fit_pose({q+a,t+a,nullptr,n,n,1},out[i]);
    }
    return 0;
}
extern "C" int geom_scalar(int bases,const Point *bank,int count,const UaPair *pairs,Result *out,
                        int *bestmap,int *history,Pose *poses,int workers) {
    if (workers!=1 && workers!=4) return -1;
    std::vector<int> pos(count+1);
    for(int i=0;i<count;++i){
        auto p=pairs[i];
        if(p.n<=0 || p.m<=0 || p.query<0 || p.query>bases-p.n ||
           p.target<0 || p.target>bases-p.m || p.n<3 || p.m<3 ||
           pos[i]>INT32_MAX-p.n) return -2;
        pos[i+1]=pos[i]+p.n;
    }
    #pragma omp parallel num_threads(workers) if(workers>1)
    {
        std::vector<Point> x;
        std::vector<int> map;
        #pragma omp for schedule(dynamic,4)
        for(int i=0;i<count;i++){
            const auto a=pairs[i];
            const Point *q=bank+a.query, *t=bank+a.target;
            Result& r=out[i];
            r.orthogonal_error=r.det_error=0.;
            x.resize(a.n);
            map.resize(a.n);
            for(int seed=0;seed<POSES;seed++){
                Pose pose;
                r.status[seed]=uint8_t(initial(q,t,a.n,a.m,seed,pose));
                audit_rotation(r,pose);
                for(int it=0;it<STEPS;it++){
                    const int s=seed*STEPS+it;
                    for(int k=0;k<a.n;++k)x[k]=transformed(q[k],pose);
                    float score=affine(2,a.n,a.m,nullptr,nullptr,
                         reinterpret_cast<const float*>(x.data()),reinterpret_cast<const float*>(t),
                         a.scale,8.f,.4f,map.data());
                    if(history)std::copy_n(map.data(),a.n,history+size_t(s)*pos.back()+pos[i]);
                    refine({q,t,map.data(),a.n,a.m,0},s,a.scale,pose,score,r,bestmap+pos[i]);
                    if(poses)poses[size_t(s)*count+i]=pose;
                }
            }
        }
    }
    return 0;
}
