// Track 2B-1. No fast math or contraction. All arrays are C-contiguous.
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
using std::vector;
using U8=uint8_t;
using DP=float(*)(int,int,int,const char*,const char*,const float*,const float*,float,float,float,int*);
struct Stems {
    const double *blocks, *pairs; // n_bp,span,mid,mean_prob,first_pair ; i,j,p
    int n, len;
};
struct Template {
    Stems st;
    const double *geom;
    const U8 *valid, *direct;
};
struct Query {
    Stems st;
    const int *a, *b;
    const float *weighted; // NumPy float32 wp*w, already rounded
    const double *gauss;
    int64_t *stats;
    DP affine;
    int edges;
    float wc;
};
struct Scratch {
    vector<double> prev, cur;
    vector<U8> path;
    vector<float> cor, orig, sc;
    vector<int> map, last;
};
static thread_local Scratch w;

extern "C" int exact_init(int sz_t,int sz_q){
    return int(sizeof(Template)==sz_t && sizeof(Query)==sz_q &&
               std::fegetround()==FE_TONEAREST && sizeof(float)==4 && sizeof(double)==8);
}

static double corridor0(const Query &q, const Stems &t, float *c) {
    const Stems &s=q.st;
    const int n=s.n, m=t.n;
    const size_t size=size_t(s.len)*t.len;
    std::fill(c,c+size,0.0f);
    if(!n || !m) return 0.;
    auto &prev=w.prev; auto &cur=w.cur;
    prev.assign(m+1,0.);
    cur.assign(m+1,0.);
    w.path.resize(size_t(n)*m);
    int total=0;
    for(int a=0;a<n;++a){
        const double *u=s.blocks+5*a;
        total+=int(u[0]);
        for(int b=0;b<m;++b){
            const double *v=t.blocks+5*b;
            const double lens=std::min(u[0],v[0])/std::max(u[0],v[0]);
            const double spans=std::min(u[1],v[1])/std::max(u[1],v[1]);
            const double pos=std::max(0.,1.-2.*std::abs(u[2]-v[2]));
            const double score=u[3]*(0.45*lens+0.30*spans+0.25*pos)*std::min(u[0],v[0]);
            const double diag=prev[b]+score,up=prev[b+1],left=cur[b];
            U8 &p=w.path[size_t(a)*m+b];
            if(diag>=up && diag>=left && score>1.) {cur[b+1]=diag;p=1;}
            else if(up>=left) {cur[b+1]=up;p=2;}
            else {cur[b+1]=left;p=3;}
        }
        prev.swap(cur);
    }
    int a=n,b=m,matched=0;
    while(a>0 && b>0){
        const U8 p=w.path[size_t(a-1)*m+b-1];
        if(p==2){--a;continue;}
        if(p==3){--b;continue;}
        const double *u=s.blocks+5*(--a);
        const double *v=t.blocks+5*(--b);
        const int nq=int(u[0]),nt=int(v[0]);
        matched+=std::min(nq,nt);
        const double wt=std::min(1.,u[3]);
        for(int k=0;k<nq;++k){
            const int kt=nq>1 ? int(std::nearbyint(double(k*(nt-1))/double(nq-1))) : 0;
            const double *qp=s.pairs+3*(int(u[4])+k), *tp=t.pairs+3*(int(v[4])+kt);
            for(int d=-2;d<=2;++d){
                const double val=wt*qp[2]*q.gauss[d+2];
                for(int j=0;j<2;++j){
                    const int col=int(tp[j])+d;
                    if(col>=0 && col<t.len){
                        float &e=c[size_t(int(qp[j]))*t.len+col];
                        e=float(std::max(double(e),val));
                    }
                }
            }
        }
    }
    return double(matched)/double(std::max(1,total)); // Python round(...,4) at caller.
}
extern "C" double exact_corridor(const Query *q,const Template *t,float *out) {
    return corridor0(*q,t->st,out);
}
static void path0(const Query &q,const Template &t,const float *sp,const float *cor,int *m) {
    int64_t *stats=q.stats;
    const int n=q.st.len,l=t.st.len;
    const size_t cells=size_t(n)*l;
    auto &orig=w.orig;
    auto &sc=w.sc;
    auto &last=w.last;
    orig.resize(cells);
    for(size_t i=0;i<cells;++i)orig[i]=sp[i]+q.wc*cor[i];
    auto align=[&](const float *x){q.affine(1,n,l,nullptr,nullptr,x,nullptr,1.f,8.f,.4f,m);};
    ++stats[0];
    align(orig.data());
    if(!q.edges){++stats[1];return;}
    last.resize(q.edges);
    bool any=false;
    for(int i=0;i<q.edges;++i){
        int v=m[q.b[i]];
        last[i]=v>=0 && t.valid[v] ? v : -1;
        any|=last[i]>=0;
    }
    if(!any){++stats[2];return;}
    ++stats[3];
    for(int rep=0;rep<2;++rep){
        sc=orig;
        for(int i=0;i<q.edges;++i){
            if(last[i]<0)continue;
            const double *row=t.geom+size_t(last[i])*l;
            float *z=sc.data()+size_t(q.a[i])*l;
            double weight=double(q.weighted[i]);
            // Vectorize columns, never the outer scatter with repeated targets.
            for(int j=0;j<l;++j) z[j]+=float(weight*row[j]);
        }
        align(sc.data());
        if(rep)return;
        bool fixed=true;
        any=false;
        for(int i=0;i<q.edges;++i){
            int v=m[q.b[i]];
            v=v>=0 && t.valid[v] ? v : -1;
            fixed&=(last[i]==v);
            any|=(v>=0);
            last[i]=v;
        }
        if(!any){++stats[4];return;}
        if(fixed){++stats[5];return;}
        ++stats[6];
    }
}
extern "C" void exact_path(const Query *q,const Template *t,const float *sp,const float *cor,int *m){
    path0(*q,*t,sp,cor,m);
}

// Per-UID scoring shared across eligible chains. No pre-truncation.
extern "C" void exact_group(const Query *q,const Template *bank,const int *ids,const int *positions,int count,
    const float *sp,const float *cos,const char *query,const char *target,
    int16_t *maps,int16_t *aligned,int16_t *matches,int16_t *direct,int16_t *usable,U8 *tiers){
    const int n=q->st.len;
    w.map.resize(n);
    for(int z=0;z<count;++z){
        int p=positions[z];
        const Template &t=bank[ids[p]];
        const int l=t.st.len;
        w.cor.resize(size_t(n)*l);
        corridor0(*q,t.st,w.cor.data());
        int* m=w.map.data();
        path0(*q,t,sp,w.cor.data(),m);
        int na=0,nm=0,nd=0,nu=0;
        for(int i=0;i<n;++i){
            const int j=m[i];
            maps[size_t(p)*n+i]=int16_t(j);
            if(j<0)continue;
            ++na;
            nm+=query[i]==target[j] && query[i]!='N';
            nd+=t.direct[j];
            nu+=t.direct[j] && query[i]!='N' && target[j]!='N' && cos[size_t(i)*l+j]>-1.f;
        }
        aligned[p]=na; matches[p]=nm; direct[p]=nd; usable[p]=nu;
        tiers[p]=na ? (nm*20<=19*na && (n!=l || std::memcmp(query,target,n)!=0) ? 1 : 2) : 0;
    }
}

