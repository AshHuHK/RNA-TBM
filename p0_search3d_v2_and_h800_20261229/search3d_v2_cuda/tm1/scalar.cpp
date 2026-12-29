// Diagnostic scalar DP. Explicit bottom-then-right scan, no device endpoint keys.
#include "rigid_math.h"
#include <algorithm>
#include <vector>
using namespace fit;
extern "C" float tm1_scalar_dp(const Point *q,int n,const Point *t,int m,float scale,int *map) {
    std::vector<float> h(m+1,0),f(m+1,-1.e12f),east(n+1);
    std::vector<unsigned char> history(size_t(n)*m);
    for(int i=1;i<=n;i++){
        float diag=0,gap=-1.e12f;
        for(int j=1;j<=m;j++){
            const float x=q[i-1].x-t[j-1].x,y=q[i-1].y-t[j-1].y,z=q[i-1].z-t[j-1].z;
            float score=1.f/(1.f+(x*x+y*y+z*z)*scale);
            float vertical=h[j]-.6f,horizontal=h[j-1]-.6f;
            unsigned char bits=0;
            if(f[j]>=vertical)bits|=4;else f[j]=vertical;
            if(gap>=horizontal)bits|=8;else gap=horizontal;
            float value=diag+score;
            unsigned side=0;
            if(f[j]>value){value=f[j];side=1;}
            if(gap>value){value=gap;side=2;}
            diag=h[j];h[j]=value;
            history[size_t(i-1)*m+j-1]=bits|side;
        }
        east[i]=h[m];
    }
    int i=n,j=1;
    float best=h[1];
    for(int c=2;c<=m;c++)if(h[c]>best){best=h[c];j=c;}
    for(int r=1;r<n;r++)if(east[r]>best){best=east[r];i=r;j=m;}
    std::fill_n(map,n,-1);
    int state=0;
    while(i>0&&j>0){
        unsigned char a=history[size_t(i-1)*m+j-1];
        if(state==0)state=a&3;
        if(state==2){j--;if(!(a&8))state=0;}
        else if(state==1){i--;if(!(a&4))state=0;}
        else map[--i]=--j;
    }
    return best;
}
extern "C" int geom_scalar(int bases,const Point *xyz,int count,const UaPair *pairs,Result *out,int *winner,int *history,Pose *poses,int threads){
    if(threads!=1)return -1;
    size_t size=0;
    for(int i=0;i<count;i++){
        auto a=pairs[i];
        if(a.n<3||a.m<3||a.query<0||a.target<0||a.query>bases-a.n||a.target>bases-a.m)return -2;
        size+=a.n;
    }
    size_t off=0;
    for(int i=0;i<count;i++){
        auto a=pairs[i];int n=a.n,m=a.m;
        auto q=xyz+a.query,t=xyz+a.target;
        std::vector<Point> tx(n);
        std::vector<int> path(n);
        std::vector<double> weights(n);
        Result& r=out[i];r.det_error=r.orthogonal_error=0;
        for(int s=0;s<6;s++){
            Pose p;
            r.status[s]=initial(q,t,n,m,s,p);
            audit_rotation(r,p);
            for(int j=0;j<3;j++){
                const int step=s*3+j;
                for(int l=0;l<n;l++)tx[l]=transformed(q[l],p);
                r.dp[step]=tm1_scalar_dp(tx.data(),n,t,m,a.scale,path.data());
                int hits=0;
                r.status[6+step]=refine_irls({q,t,path.data(),n,m,0},a.scale,p,weights.data(),r.tm[step],hits);
                audit_rotation(r,p);
                if(history)std::copy_n(path.data(),n,history+off+size*step);
                if(poses)poses[step*count+i]=p;
                if(!step||r.tm[step]>r.tm[r.best]){
                    r.pose=p;r.best=step;r.matched=hits;
                    std::copy_n(path.data(),n,winner+off);
                }
            }
        }
        off+=n;
    }
    return 0;
}
