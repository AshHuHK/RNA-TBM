// Test-only. Receive anchor correspondences from a full host sort in Python.
// Check the 48 fine steps using the existing frozen fit primitive and scalar affine DP.
#include "search3d_v2_tm1.h"
#include "rigid_math.h"
#include <vector>
#include <algorithm>
#include <cstring>
using namespace fit;
extern "C" float tm1_scalar_dp(const Point*,int,const Point*,int,float,int*);
extern "C" void verify_fine(const Point *q,int n,const Point *t,int m,float scale,const Result *inc,
          const int *winner,const int *maps,const int *reason,TM1Fine *out,int *finalmap) {
    Pose incumbent=inc->pose;
    std::vector<Point> x(n);
    std::vector<int> path(n);
    std::vector<double> weights(n);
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
            tm1_scalar_dp(x.data(),n,t,m,scale,path.data());
            int k=0;
            out->fit_status[step]=refine_irls({q,t,path.data(),n,m,0},scale,p,weights.data(),out->values[step],k);
            if(out->values[step]>high){
                high=out->values[step];incumbent=p;out->best=step;out->matched=k;
                std::copy_n(path.data(),n,finalmap);
            }
        }
    }
    std::memcpy(&out->pose,&incumbent,sizeof(Pose));
    out->tm=high;
}
