// Independent tm_mode=1 oracle, extension of my frozen A0 scalar.
// Compile in strict IEEE mode, in particular no fused products or reassociation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
using std::vector;
using D=std::array<double,3>;
using F=std::array<float,3>;
using M=std::array<D,3>;
using IJ=std::pair<int,int>;
using Links=vector<IJ>;
constexpr M I={{{1,0,0},{0,1,0},{0,0,1}}};
struct Transform { M axes=I; D offset{}; };
static_assert(sizeof(Transform)==96 && sizeof(F)==12);
struct Step { Transform out; double tm; float dp; int fit, matched, seed, iter, active; };
static_assert(sizeof(Step)==128);
struct Round {
 int end_i,end_j,trials,winner,stopped;
 double scores[4];
};
static_assert(sizeof(Round)==56);
struct Summary {
 double orth,det_err;
 int best,base,seedfit[18],reason[12],start[12][3];
};
struct Pair {
 int n,m,den;
 const F *x,*y;
 const int *ix,*iy;
 float scale;
 double d0;
};
static D to64(F p){return {p[0],p[1],p[2]};}
static D operator+(D a,D b){for(int i=0;i<3;i++)a[i]+=b[i];return a;}
static D operator-(D a,D b){for(int i=0;i<3;i++)a[i]-=b[i];return a;}
static D operator*(D a,double s){for(double& x:a)x*=s;return a;}
static double ip(D a,D b){return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2];}
static double norm2(D a){return ip(a,a);}
static D normalized(D a){return a*(1./std::sqrt(norm2(a)));}
static D normal(D a,D b){
 D c;
 for(int i=0;i<3;i++){
  int j=(i+1)%3,k=(i+2)%3;
  c[i]=a[j]*b[k]-a[k]*b[j];
 }
 return c;
}
static double volume(const M& a){return ip(normal(a[0],a[1]),a[2]);}
static D map_point(D x,const Transform& tr){
 D y;for(int k=0;k<3;k++)y[k]=ip(x,tr.axes[k])+tr.offset[k];return y;
}
static void audit(const M& r,Summary& s){
 s.det_err=std::max(s.det_err,std::abs(volume(r)-1.));
 for(int j=0;j<3;j++) for(int k=0;k<=j;k++)
  s.orth=std::max(s.orth,std::abs(ip(r[j],r[k])-(j==k)));
}
// Jacobi with explicit scalar column pairs. The two leading singular axes
// determine the unique proper rigid transform except in the flagged cases.
static int solve(const Pair& a,const Links& pairs,Transform& prev,const vector<double>* weights=nullptr){
 if(pairs.size()<3)return 1;
 D mx{},my{};
 double sw=0.;size_t at=0;
 if(weights){
  for(double v:*weights)sw+=v;
  if(!(sw>1.e-12))return 2;
 }
 for(auto [i,j]:pairs){
  const double w=weights?(*weights)[at++]/sw:1.;
  mx=mx+to64(a.x[i])*w;my=my+to64(a.y[j])*w;
 }
 if(!weights){mx=mx*(1./pairs.size());my=my*(1./pairs.size());}
 at=0;
 M h{},v=I;
 double xx=0.,yy=0.;
 for(auto [i,j]:pairs){
  const D x=to64(a.x[i])-mx,y=to64(a.y[j])-my;
  const double w=weights?(*weights)[at++]/sw:1.;
  xx+=w*norm2(x);yy+=w*norm2(y);
  for(int k=0;k<3;k++)h[k]=h[k]+x*(y[k]*w);
 }
 if(xx==0.||yy==0.)return 2;
 for(int sweep=0;sweep<14;sweep++){
  int changes=0;
  for(int j=0;j<2;j++)for(int k=j+1;k<3;k++){
   const double f=norm2(h[j]),g=norm2(h[k]),e=ip(h[j],h[k]);
   if(e==0.||std::abs(e)<=2.e-16*std::sqrt(f*g))continue;
   ++changes;
   double z=(g-f)/(2.*e),t=(z<0.?-1.:1.)/(std::abs(z)+std::sqrt(1.+z*z));
   double c=1./std::sqrt(1.+t*t),s=c*t;
   for(M *mat:{&h,&v}){
    auto left=(*mat)[j],right=(*mat)[k];
    (*mat)[j]=left*c-right*s;
    (*mat)[k]=left*s+right*c;
   }
  }
  if(!changes)break;
 }
 for(int j=0;j<2;j++)for(int k=j+1;k<3;k++)if(norm2(h[j])<norm2(h[k])){
  std::swap(h[j],h[k]);std::swap(v[j],v[k]);
 }
 double eps=1e-10*std::max(1.,std::sqrt(norm2(h[0])));
 double second=std::sqrt(norm2(h[1])),third=std::sqrt(norm2(h[2]));
 if(second<=eps)return 3;
 bool flip=third>eps && volume(h)*volume(v)<0.;
 if(flip&&second-third<=eps)return 4;
 for(M *basis:{&h,&v}){
  auto& b=*basis;
  b[0]=normalized(b[0]); b[1]=normalized(b[1]-b[0]*ip(b[0],b[1]));
  b[2]=normal(b[0],b[1]);
 }
 Transform tr;
 for(int k=0;k<3;k++){
  tr.axes[k]=(h[0]*v[0][k]+h[1]*v[1][k])+h[2]*v[2][k];
  tr.offset[k]=my[k]-ip(mx,tr.axes[k]);
 }
 prev=tr;
 return flip?5:0;
}
static float align_free(const Pair& a,const Transform& tr,Links& links,vector<uint8_t>& trace,Round& round){
 // Row-major memory, explicit predecessor states. Code 1 decrements query,
 // code 2 decrements template. Gap ties extend, H ties prefer diagonal.
 const float bad=-1.e12f;
 vector<float> up(a.m+1,bad),row(a.m+1);
 float right_best=bad;int right_i=0;
 for(int i=0;i<a.n;i++){
  D p=map_point(to64(a.x[i]),tr);
  F x={float(p[0]),float(p[1]),float(p[2])};
  float diag=row[0],side=bad;
  row[0]=0.f;
  for(int j=1;j<=a.m;j++){
   float top=row[j],left=row[j-1];
   float vs=up[j],hs=side;
   uint8_t code=0;
   if(vs>=top-.6f){up[j]=vs;code|=4;}else up[j]=top-.6f;
   if(hs>=left-.6f){side=hs;code|=8;}else side=left-.6f;
   F y=a.y[j-1];
   float u=x[0]-y[0],v=x[1]-y[1],w=x[2]-y[2];
   float delta=1.f/(1.f+((u*u+v*v)+w*w)*a.scale);
   float best=diag+delta;int dir=0;
   if(up[j]>best){best=up[j];dir=1;}
   if(side>best){best=side;dir=2;}
   row[j]=best;diag=top;trace[size_t(i)*a.m+(j-1)]=code|dir;
  }
  if(i+1<a.n&&row[a.m]>right_best){right_best=row[a.m];right_i=i+1;}
 }
 // Border ties are reduced in logical bottom-first order, independently of visitation.
 int state=0,i=a.n,j=1;
 for(int col=2;col<=a.m;col++)if(row[col]>row[j])j=col;
 float terminal=row[j];
 if(right_best>terminal){i=right_i;j=a.m;terminal=right_best;}
 round.end_i=i;round.end_j=j;
 links.clear();
 while(i&&j){
  uint8_t code=trace[size_t(i-1)*a.m+(j-1)];
  if(!state)state=code&3;
  if(!state){--i;--j;links.push_back({i,j});}
  else if(state==1){--i;state=(code&4)?1:0;}
  else {--j;state=(code&8)?2:0;}
 }
 std::reverse(links.begin(),links.end());
 return terminal;
}
static double squared(const Pair& a,const Transform& tr,IJ ij){
 return norm2(map_point(to64(a.x[ij.first]),tr)-to64(a.y[ij.second]));
}
static void irls(const Pair& a,const Links& pairs,Step& step,Round& round,Transform& pose){
 vector<double> weights(pairs.size(),1.);
 round.winner=-1;round.trials=0;round.stopped=0;
 step.tm=-1.;
 Transform candidate=pose;
 for(int k=0;k<4;k++){
  int status=solve(a,pairs,candidate,&weights);
  if(status!=0 && status!=5){round.stopped=status;break;}
  double total=0.;
  for(size_t r=0;r<pairs.size();r++){
   double inv=1./(1.+squared(a,candidate,pairs[r])*double(a.scale));
   total+=inv;weights[r]=inv*inv;
  }
  round.scores[k]=total/a.den;round.trials++;
  if(round.scores[k]>step.tm){
   round.winner=k;step.tm=round.scores[k];step.fit=status;
   pose=candidate;
  }
 }
 if(round.winner<0){
  // No valid weighted update. Score this exact path with the unchanged input pose.
  step.fit=round.stopped;double total=0.;
  for(auto ij:pairs)total+=1./(1.+squared(a,pose,ij)*double(a.scale));
  step.tm=total/a.den;
 }
 step.out=pose;
}
static Links interval(int u,int v,int b){
 Links z;for(int j=0;j<b;j++)z.emplace_back(u+j,v+j);
 return z;
}
static bool continuous(const int* idx,int start,int b){return idx[start+b-1]-idx[start]==b-1;}
static vector<int> starts(const int *ix,int len,int b,int stride){
 vector<int> u;
 for(int64_t i=0;i<len-b;i+=stride)if(continuous(ix,i,b))u.push_back(int(i));
 if(continuous(ix,len-b,b))u.push_back(len-b);
 return u;
}

static vector<Links> proposals(const Pair& a,const Links& coarse,const Transform& winner,Summary& z){
 vector<Links> g(12);
 int k=std::min(a.n,a.m);
 static constexpr int pct[7][2]={{2,2},{1,1},{3,3},{1,2},{2,1},{2,3},{3,2}};
 for(int s=1;s<8;s++){
  int b=std::max(3,k/(s<=3?2:3));
  auto start=[b](int l,int quart){
   int64_t q=(int64_t(l-1)*quart-2LL*(b-1))/4;
   return std::clamp(int(q),0,l-b);
  };
  int u=start(a.n,pct[s-1][0]),v=start(a.m,pct[s-1][1]);
  if(!continuous(a.ix,u,b)||!continuous(a.iy,v,b)){z.reason[s]=1;continue;}
  g[s]=interval(u,v,b);
 }
 int b=std::min(8,k),stride=std::max(1,k/16);
 vector<int> us=starts(a.ix,a.n,b,stride),vs=starts(a.iy,a.m,b,stride);
 // Keep the three best distinct signed offsets. No matrix of window pairs.
 using Candidate=std::tuple<double,int,int>;
 vector<Candidate> top;
 for(int u:us)for(int v:vs){
  double sum=0.;
  for(int r=0;r<b;r++)for(int t=r+1;t<b;t++){
   double d=std::sqrt(norm2(to64(a.x[u+r])-to64(a.x[u+t])))
           -std::sqrt(norm2(to64(a.y[v+r])-to64(a.y[v+t])));
   sum+=d*d;
  }
  Candidate key={std::sqrt(sum/(b*(b-1)/2))/a.d0,u,v};
  auto pos=std::find_if(top.begin(),top.end(),[=](const Candidate& c){
   return std::get<2>(c)-std::get<1>(c)==v-u;});
  if(pos!=top.end()){
   if(key<*pos)*pos=key;else continue;
  }else top.push_back(key);
  std::sort(top.begin(),top.end());if(top.size()>3)top.pop_back();
 }
 for(size_t i=0;i<top.size();i++)g[8+i]=interval(std::get<1>(top[i]),std::get<2>(top[i]),b);
 // A matched segment may contain DP gaps, but never bridge a missing original coordinate.
 int w=std::max(3,int(coarse.size()/2));
 double best=std::numeric_limits<double>::infinity();
 for(int s=0;s+w<=int(coarse.size());s++){
  auto [i0,j0]=coarse[s];auto [i1,j1]=coarse[s+w-1];
  if(!continuous(a.ix,i0,i1-i0+1)||!continuous(a.iy,j0,j1-j0+1))continue;
  double v=0.;
  for(int j=s;j<s+w;j++)v+=squared(a,winner,coarse[j]);
  if(v<best){best=v;g[11]=Links(coarse.begin()+s,coarse.begin()+s+w);}
 }
 return g;
}
// rc 1: invalid length, 2: numeric/index error, 3: resource exhausted.
// Caller owns 66 Step, 66*n int maps, Summary, 66 Round. All slots have stable IDs.
extern "C" int oracle_tm1(int n,int m,int den,const F *x,const F *y,const int *ix,const int *iy,
                      float scale,double d0,int fine,Step *steps,int *maps,Summary *summary,Round *rounds){
 try{
  if(n<3||m<3||den<n)return 1;
  if(!x||!y||!rounds||!ix||!iy||!maps||!steps||!summary||!(scale>0.f)||!std::isfinite(scale)||!(d0>0.)||!std::isfinite(d0))return 2;
  if(m==INT32_MAX||n==INT32_MAX||uint64_t(n)*m+uint64_t(n)*300+uint64_t(m)*12>(uint64_t(36)<<30))return 3;
  const Pair a{n,m,den,x,y,ix,iy,scale,d0};
  for(int j=0;j<2;j++){
   const F* points=j?y:x;const int* ind=j?iy:ix;
   for(int i=0;i<(j?m:n);i++){
    if(ind[i]<0||(i&&ind[i]<=ind[i-1]))return 2;
    for(float f:points[i])if(!std::isfinite(f))return 2;
   }
  }
  auto& z=*summary;z=Summary{};z.best=z.base=-1;
  std::fill(z.seedfit,z.seedfit+18,-1);
  std::fill(maps,maps+size_t(66)*n,-1);
  for(int j=0;j<66;j++){steps[j]=Step{};rounds[j]=Round{};}
  vector<uint8_t> trace(size_t(n)*m);
  Links pairs,best_links;
  auto iterate=[&](int start,int count,int seed,Transform pose){
   audit(pose.axes,z);
   for(int it=0;it<count;it++){
    int r=start+it;auto& step=steps[r];
    step.active=1;step.seed=seed;step.iter=it;step.dp=align_free(a,pose,pairs,trace,rounds[r]);
    step.matched=int(pairs.size());
    for(auto [i,j]:pairs)maps[size_t(r)*n+i]=j;
    irls(a,pairs,step,rounds[r],pose);
    audit(pose.axes,z);
    if(!std::isfinite(step.tm)||!std::isfinite(step.dp))throw std::domain_error("score");
    if(z.best<0||step.tm>steps[z.best].tm){z.best=r;best_links=pairs;}
   }
  };
  const int k=std::min(n,m);
  for(int seed=0;seed<6;seed++){
   Transform prior;Links initial;
   if(seed==1)for(int i=0;i<k;i++)initial.emplace_back(int64_t(i)*(n-1)/(k-1),int64_t(i)*(m-1)/(k-1));
   if(seed==2)initial=interval(0,0,std::min(k,8));
   if(seed==3)initial=interval(n-std::min(k,8),m-std::min(k,8),std::min(k,8));
   if(seed>=4){
    int b=seed==4?std::max(3,k/2):std::min(8,k);
    initial=interval((n-b)/2,(m-b)/2,b);
   }
   z.seedfit[seed]=seed?solve(a,initial,prior):0;
   iterate(seed*3,3,seed,prior);
  }
  z.base=z.best;
  if(fine){
   const Transform base=steps[z.base].out;
   vector<Links> seeds=proposals(a,best_links,base,z);
   std::set<Links> used;
   for(int s=0;s<12;s++){
    Transform prior=base;
    z.seedfit[6+s]=0;
    if(s){
     const auto& p=seeds[s];
     if(p.empty()){if(!z.reason[s])z.reason[s]=2;z.seedfit[6+s]=-1;continue;}
     z.start[s][0]=p.front().first;z.start[s][1]=p.front().second;z.start[s][2]=int(p.size());
     if(!used.insert(p).second){z.reason[s]=3;z.seedfit[6+s]=-1;continue;}
     int status=solve(a,p,prior);z.seedfit[6+s]=status;
     if(status>0&&status<5){z.reason[s]=4;continue;}
    }
    iterate(18+4*s,4,s,prior);
   }
  }
  return 0;
 }catch(const std::bad_alloc&){return 3;}catch(const std::length_error&){return 3;}catch(...){return 2;}
}
