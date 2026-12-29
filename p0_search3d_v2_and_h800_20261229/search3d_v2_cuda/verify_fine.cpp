// Test-only. Receive anchor correspondences from a full host sort in Python.
// Check the 48 fine steps using the existing frozen fit primitive and scalar affine DP.
#include "search3d_v2.h"
#include "rigid_math.h"
#include <vector>
#include <algorithm>
#include <cstring>
using namespace fit;
extern "C" float affine(int,int,int,const char*,const char*,const float*,const float*,float,float,float,int*);
extern "C" void verify_fine(const Point *q,int n,const Point *t,int m,float scale,const Result *inc,
          const int *winner,const int *maps,const int *reason,S3Fine *out,int *finalmap) {
    Pose incumbent=inc->pose;
    std::vector<Point> x(n);
    std::vector<int> path(n);
    double high=inc->tm[inc->best];
    out->best=-1;out->matched=inc->matched;
    std::copy_n(winner,n,finalmap);
    for(int h=0;h<12;h++){
        Pose p=inc->pose;
        int status=reason[h];
        if(h&&!status){
            int rc=fit_pose({q,t,maps+n*h,n,m,0},p);
            if(rc!=OK&&rc!=CORRECTED)status=rc;
        }
        out->skip[h]=status;
        for(int step=4*h;step<4*h+4;step++){
            if(status){out->fit_status[step]=255;out->values[step]=-1;continue;}
            for(int i=0;i<n;i++)x[i]=transformed(q[i],p);
            affine(2,n,m,nullptr,nullptr,(const float*)x.data(),(const float*)t,scale,8.f,.4f,path.data());
            out->fit_status[step]=fit_pose({q,t,path.data(),n,m,0},p);
            double total=0;int k=0;
            for(int i=0;i<n;i++)if(path[i]>=0){
                Vec diff=sub(apply(q[i],p),widen(t[path[i]]));
                total+=1./(1.+dot(diff,diff)*double(scale));k++;
            }
            out->values[step]=total/n;
            if(total/n>high){
                high=total/n;incumbent=p;out->best=step;out->matched=k;
                std::copy_n(path.data(),n,finalmap);
            }
        }
    }
    std::memcpy(&out->pose,&incumbent,sizeof(Pose));
    out->tm=high;
}
