// Single-threaded affine NW and TM-kernel DP. Output M[i] = target index or -1.
// mode 0 takes sequences, 1 a score matrix, 2 a pair of Cartesian arrays.
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
extern "C" float ua_wide(int mode,int n,int m,const char* a,const char* b,const float* x,const float* y,float scale,float op,float ext,int* map){
 const float bad=-1.e12f;
 std::vector<float> h(m+1),v(m+1,bad);
 std::vector<uint8_t> path(map?(size_t)n*m:0);
 h[0]=0;for(int j=1;j<=m;++j) h[j]=-op-ext*(j-1);
 for(int i=1;i<=n;i++){
  float diag=h[0],horiz=bad;
  h[0]=-op-ext*(i-1);
  for(int j=1;j<=m;j++){
   float old=h[j],vi=v[j]-ext,vo=old-op,hi=horiz-ext,ho=h[j-1]-op;
   uint8_t tr=(vi>=vo?4:0)|(hi>=ho?8:0);
   v[j]=std::max(vi,vo);horiz=std::max(hi,ho);
   float s;
   if(mode==0) s=(a[i-1]==b[j-1] && a[i-1]!='N')?2.0f:-1.5f;
   else if(mode==1) s=x[(i-1)*m+j-1];
   else {
    float u=x[3*i-3]-y[3*j-3],w=x[3*i-2]-y[3*j-2],z=x[3*i-1]-y[3*j-1];
    s=1.f/(1.f+(u*u+w*w+z*z)*scale)-.075f;
   }
   float f=diag+s;diag=old;
   uint8_t best=0;
   if(v[j]>f){f=v[j];best=1;}
   if(horiz>f){f=horiz;best=2;}
   h[j]=f;
   if(map)path[(i-1)*m+(j-1)]=tr|best;
  }
 }
 if(map){
  std::fill(map,map+n,-1);
  int i=n,j=m,state=0;
  while(i>0 && j>0){
   uint8_t p=path[(i-1)*m+j-1];
   if(!state)state=p&3;
   if(state==1){--i;if(!(p&4)) state=0;}
   else if(state==2){--j;if(!(p&8)) state=0;}
   else{map[--i]=--j;}
  }
 }
 return h[m];
}
