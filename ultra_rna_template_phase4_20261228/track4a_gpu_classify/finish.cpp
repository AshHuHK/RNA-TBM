// This library has no CUDA dependency. It is safe to load before creating producer processes.
#include "common4.h"
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
thread_local std::string error_text;
struct Inspect {
    const Audit *gpu; int i,count,n;
    size_t base,cells;
    int waves;
    uint64_t* tally;
};
thread_local Inspect audit;
void check(bool b,const char* label) {
    if(!b)throw std::runtime_error(std::string(label)+" at chain "+std::to_string(audit.i)+", step "+std::to_string(audit.waves));
}
void compare_corr(const float* c,size_t cells){
    check(!std::memcmp(c,audit.gpu->mat+audit.base,cells*4),"corridor mismatch");
}
void compare_step(int wave,const float* x,size_t cells,float score,const int* m,int n){
    auto &o=audit;
    int idx=wave*o.count+o.i;
    check(wave==o.waves&&wave<3&&n==o.n,"wave order");
    if(wave)check(o.gpu->status[idx-o.count]==0,"inactive chain");
    check(!std::memcmp(x,o.gpu->mat+(wave+1)*o.cells+o.base,cells*4),"scoring matrix mismatch");
    check(!std::memcmp(&score,o.gpu->scores+idx,4),"affine score bit mismatch");
    check(!std::memcmp(m,o.gpu->paths+idx*n,n*4),"traceback mismatch");
    o.tally[wave]++;o.tally[3+wave]+=cells;o.tally[6+wave]+=n;
    o.waves++;
}
void stop(int tag){
    for(int wave=audit.waves-1;wave<3;++wave){
        check(audit.gpu->status[wave*audit.count+audit.i]==tag,"stop mismatch");
    }
    audit.tally[8+tag]++;
}
}
#include "oracle4.hpp"

extern "C" const char* cpu4_error(){return error_text.c_str();}
extern "C" int cpu4_audit(const Query* q,const Template* bank,const int32_t* ids,
                           const Packet* p,const float* sp,const Audit* gpu,const int16_t* maps,
                           size_t cells,uint64_t* tally) {
    try{
        int n=p->n;
        std::vector<int> m(n);
        audit={gpu,0,p->count,n,0,cells,0,tally};
        for(int k=0;k<p->count;++k) {
            audit.i=k;audit.waves=0;
            const Template &t=bank[ids[k]];
            size_t sz=n*t.st.len;
            check(audit.base+sz<=cells,"cells");
            w.cor.resize(sz);
            corridor0(*q,t.st,w.cor.data());
            path0(*q,t,sp+p->off[k],w.cor.data(),m.data());
            for(int i=0;i<n;++i)check(m[i]==maps[k*n+i],"narrowed map mismatch");
            audit.base+=sz;
        }
        check(audit.base==cells,"matrix coverage");
        return 0;
    }catch(const std::exception& e){error_text=e.what();return -1;}
}
extern "C" int cpu4_finish(int n,int count,const Template* bank,const int32_t *ids,const int* offsets,
                           const int *uid_pos,const char *query,const char *target,
                           const float* cos,const int16_t* maps,int16_t* counts,uint8_t *tier){
    for(int k=0;k<count;++k) {
        const auto &r=bank[ids[k]];
        const int width=r.st.len;
        const char* tpl=target+uid_pos[k];
        const float* local=cos+offsets[k];
        int a=0,b=0,c=0,d=0;
        for(int i=0;i<n;++i) {
            int j=maps[k*n+i];
            if(j==-1)continue;
            if(j<0||j>=width)return -1;
            ++a;b+=query[i]==tpl[j]&&query[i]!='N';
            c+=r.direct[j];
            d+=r.direct[j]&&query[i]!='N'&&tpl[j]!='N'&&local[i*width+j]>-1.f;
        }
        counts[k]=a;counts[k+count]=b;counts[k+count*2]=c;counts[k+count*3]=d;
        tier[k]=a?(b*20<=19*a && (width!=n||std::memcmp(query,tpl,n))?1:2):0;
    }
    return 0;
}
