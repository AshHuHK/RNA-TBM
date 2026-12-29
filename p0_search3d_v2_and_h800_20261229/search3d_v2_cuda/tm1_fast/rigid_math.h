#pragma once
#include <cmath>
#include <cstdint>
#include "ultra_affine_v2.h"

#ifdef __CUDACC__
#define FIT_FN __host__ __device__ __forceinline__
#else
#define FIT_FN inline
#endif

namespace fit {
constexpr int POSES=6, STEPS=3, N=POSES*STEPS;
struct Point {float x,y,z;};
struct Vec {double x,y,z;};
struct Pose { Vec r0,r1,r2,t; }; // columns of the row-vector rotation, then translation
struct Result {
    double tm[N];
    Pose pose;
    double orthogonal_error,det_error;
    float dp[N];
    uint8_t status[POSES+N];
    int best, matched;
};
static_assert(sizeof(Point)==12 && sizeof(Vec)==24 && sizeof(Pose)==96 && sizeof(Result)==360,"fit ABI");
enum : int { OK=0, TOO_FEW=1, ZERO=2, LINE=3, AMBIGUOUS=4, CORRECTED=5 };
FIT_FN Vec widen(Point a){return {a.x,a.y,a.z};}
FIT_FN Vec add(Vec a,Vec b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
FIT_FN Vec sub(Vec a,Vec b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
FIT_FN Vec mul(Vec a,double w){return {a.x*w,a.y*w,a.z*w};}
FIT_FN double dot(Vec a,Vec b){return (a.x*b.x+a.y*b.y)+a.z*b.z;}
FIT_FN Vec cross(Vec a,Vec b){
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
FIT_FN double norm(Vec a){return sqrt(dot(a,a));}
FIT_FN Vec unit(Vec a){return mul(a,1./norm(a));}
FIT_FN double larger(double a,double b){return a>b?a:b;}
FIT_FN Pose identity(){return {{1,0,0},{0,1,0},{0,0,1},{0,0,0}};}
FIT_FN Vec rotate(Vec x,const Pose& g){
    return {dot(x,g.r0),dot(x,g.r1),dot(x,g.r2)};
}
FIT_FN Vec apply(Point x,const Pose& p){return add(rotate(widen(x),p),p.t);}
FIT_FN Point transformed(Point x,const Pose& p) {
    Vec d=apply(x,p);
    return {float(d.x),float(d.y),float(d.z)};
}
FIT_FN double ortho(const Pose& p){
    double a=fabs(dot(p.r0,p.r0)-1.), b=fabs(dot(p.r1,p.r1)-1.), c=fabs(dot(p.r2,p.r2)-1.);
    double d=fabs(dot(p.r0,p.r1)),e=fabs(dot(p.r1,p.r2)),f=fabs(dot(p.r2,p.r0));
    return larger(larger(a,b),larger(larger(c,d),larger(e,f)));
}
FIT_FN double det(const Pose& p){return dot(cross(p.r0,p.r1),p.r2);}

// Fixed evaluation order on both devices. One-sided Jacobi rotations of H's
// columns. No squaring the condition number by explicitly forming H^T H.
FIT_FN bool jacobi(Vec& a,Vec& b,Vec& v,Vec& w){
    const double aa=dot(a,a),bb=dot(b,b),ab=dot(a,b);
    if(ab==0. || fabs(ab)<=2.e-16*sqrt(aa*bb)) return false;
    const double z=(bb-aa)/(2.*ab);
    const double t=(z>=0?1.:-1.)/(fabs(z)+sqrt(1.+z*z));
    const double c=1./sqrt(1.+t*t),s=c*t;
    Vec old=a;
    a=sub(mul(a,c),mul(b,s));
    b=add(mul(old,s),mul(b,c));
    old=v;
    v=sub(mul(v,c),mul(w,s));
    w=add(mul(old,s),mul(w,c));
    return true;
}
FIT_FN void sort2(Vec& a,Vec& b,Vec& v,Vec& w){
    if(dot(a,a)<dot(b,b)) { Vec tmp=a; a=b;b=tmp; tmp=v;v=w;w=tmp; }
}
FIT_FN Vec col(Vec x,Vec y,Vec z,double a,double b,double c){
    return add(add(mul(x,a),mul(y,b)),mul(z,c));
}
// For status 1..4 the caller's prior transform is untouched. Rank two is legal.
FIT_FN int from_cov(Vec a,Vec b,Vec c,Vec cx,Vec cy,Pose& p){
    Vec v={1,0,0}, w={0,1,0}, u={0,0,1};
    for(int z=0;z<14;++z){
        bool ab=jacobi(a,b,v,w);
        bool ac=jacobi(a,c,v,u);
        bool bc=jacobi(b,c,w,u);
        if(!(ab||ac||bc)) break;
    }
    sort2(a,b,v,w);sort2(a,c,v,u);sort2(b,c,w,u);
    const double s1=norm(a),s2=norm(b),s3=norm(c);
    const double eps=1.e-10*larger(s1,1.);
    if(s2<=eps) return LINE;
    // For rank-two data the null-space orientation is arbitrary. Classify
    // reflections only for resolved third singular vectors.
    bool reflected=s3>eps && dot(cross(a,b),c)*dot(cross(v,w),u)<0.;
    if(reflected && s2-s3<=eps) return AMBIGUOUS;
    a=unit(a);b=unit(sub(b,mul(a,dot(a,b))));
    v=unit(v);w=unit(sub(w,mul(v,dot(v,w))));
    // Completing both frames with cross products implements the proper
    // rotation, including the smallest-singular-vector flip when det < 0.
    c=cross(a,b); u=cross(v,w);
    p.r0=col(a,b,c,v.x,w.x,u.x);
    p.r1=col(a,b,c,v.y,w.y,u.y);
    p.r2=col(a,b,c,v.z,w.z,u.z);
    p.t=sub(cy,rotate(cx,p));
    return reflected?CORRECTED:OK;
}

struct Match {
    const Point *q,*t;
    const int *path;
    int n,m,seed;
    FIT_FN int length()const{
        int k=n<m?n:m;
        if(!seed)return n;
        return seed==1?k:(k<8?k:8);
    }
    FIT_FN int source(int r,int k)const{
        return seed==1 && k>1 ? int(int64_t(r)*(n-1)/(k-1)):(seed==3 ? n-k+r:r);
    }
    FIT_FN int target(int r,int k)const{
        if(!seed) return path[r];
        return seed==1 && k>1 ? int(int64_t(r)*(m-1)/(k-1)):(seed==3 ? m-k+r:r);
    }
};

FIT_FN int fit_pose(const Match& d,Pose& prev){
    const int k=d.length();
    Vec cx={},cy={};int hits=0;
    for(int r=0;r<k;++r){
        int j=d.target(r,k);
        if(j<0) continue;
        ++hits;
        cx=add(cx,widen(d.q[d.source(r,k)]));
        cy=add(cy,widen(d.t[j]));
    }
    if(hits<3) return TOO_FEW;
    cx=mul(cx,1./hits);cy=mul(cy,1./hits);
    Vec a={},b={},c={};
    double vx=0.,vy=0.;
    for(int r=0;r<k;++r){
        int j=d.target(r,k);
        if(j<0)continue;
        Vec x=sub(widen(d.q[d.source(r,k)]),cx);
        Vec y=sub(widen(d.t[j]),cy);
        vx+=dot(x,x);vy+=dot(y,y);
        a=add(a,mul(x,y.x));b=add(b,mul(x,y.y));c=add(c,mul(x,y.z));
    }
    if(vx==0. || vy==0.)return ZERO;
    return from_cov(a,b,c,cx,cy,prev);
}

FIT_FN int initial(const Point *q,const Point *t,int n,int m,int seed,Pose& p){
    p=identity();
    if(!seed)return OK;
    if(seed>=4){
        int k=n<m?n:m;
        int h=seed==4?(k/2<3?3:k/2):(k<8?k:8);
        return fit_pose({q+(n-h)/2,t+(m-h)/2,nullptr,h,h,1},p);
    }
    return fit_pose({q,t,nullptr,n,m,seed},p);
}
FIT_FN void audit_rotation(Result& r,const Pose& p){
    r.det_error=larger(r.det_error,fabs(det(p)-1.));
    r.orthogonal_error=larger(r.orthogonal_error,ortho(p));
}
// IRLS weight sums and moments follow increasing compact query index.
// Non-positive fits retain the latest valid best, or the entering pose if none.
FIT_FN double tm_eval(const Match& d,const Pose& p,double scale,double *w,double &mass){
    double sum=0.;mass=0.;
    for(int i=0;i<d.n;i++){
        int j=d.path[i];
        if(j<0)continue;
        Vec z=sub(apply(d.q[i],p),widen(d.t[j]));
        double inv=1./(1.+dot(z,z)*scale);
        sum+=inv;
        w[i]=inv*inv;
        mass+=w[i];
    }
    return sum/d.n;
}
FIT_FN int weighted(const Match& d,const double *w,double mass,Pose& candidate){
    if(mass<=1.e-12)return ZERO;
    Vec cx={},cy={};
    for(int i=0;i<d.n;i++){
        int j=d.path[i];if(j<0)continue;
        double h=w[i]/mass;
        cx=add(cx,mul(widen(d.q[i]),h));cy=add(cy,mul(widen(d.t[j]),h));
    }
    Vec a={},b={},c={};
    double vx=0.,vy=0.;
    for(int i=0;i<d.n;i++){
        int j=d.path[i];if(j<0)continue;
        double h=w[i]/mass;
        Vec x=sub(widen(d.q[i]),cx),y=sub(widen(d.t[j]),cy);
        vx+=h*dot(x,x);vy+=h*dot(y,y);
        Vec wx=mul(x,h);
        a=add(a,mul(wx,y.x));b=add(b,mul(wx,y.y));c=add(c,mul(wx,y.z));
    }
    if(vx==0.||vy==0.)return ZERO;
    return from_cov(a,b,c,cx,cy,candidate);
}
FIT_FN int refine_irls(const Match& d,double scale,Pose& prior,double *w,double& value,int& hits){
    hits=0;
    for(int i=0;i<d.n;i++)if(d.path[i]>=0){w[i]=1.;hits++;}
    value=-1.;
    double mass=hits;
    Pose candidate=prior;
    int status=TOO_FEW;
    if(hits>=3){
        #ifdef __CUDA_ARCH__
        #pragma unroll 1
        #endif
        for(int step=0;step<4;step++){
            int code=weighted(d,w,mass,candidate);
            if(code!=OK && code!=CORRECTED){if(step==0)status=code;break;}
            double score=tm_eval(d,candidate,scale,w,mass);
            if(score>value){status=code;value=score;prior=candidate;}
        }
    }
    if(value<0.)value=tm_eval(d,prior,scale,w,mass);
    return status;
}
} // namespace fit
