// Minimal native batch driver for the unmodified AGY reference.
#include "ultra_affine.h"
#include <vector>
extern "C" float affine(int,int,int,const char*,const char*,const float*,const float*,float,float,float,int*);
extern "C" int ua_cpu(int mode, int bases, const void *bank, int count, const UaPair *pairs,
                      float *scores, int *maps, int workers) {
    if ((mode!=0 && mode!=2) || bases<=0 || !bank || !pairs || !scores ||
        count<=0 || (workers!=1 && workers!=4)) return -1;
    std::vector<int> start(count);
    int64_t pos=0;
    for (int i=0;i<count;++i) {
        const auto &p=pairs[i];
        if (p.n<1 || p.m<1 || p.query<0 || p.target<0 ||
            p.query>bases-p.n || p.target>bases-p.m) return -2;
        start[i]=int(pos);
        pos+=p.n;
        if (pos>INT32_MAX) return -3;
    }
    auto *s=static_cast<const char *>(bank);
    auto *x=static_cast<const float *>(bank);
    #pragma omp parallel for schedule(dynamic,8) num_threads(workers) if(workers>1)
    for (int i=0;i<count;i++) {
        const auto &p=pairs[i];
        scores[i]=affine(mode,p.n,p.m,mode?nullptr:s+p.query,mode?nullptr:s+p.target,
                         mode?x+3*p.query:nullptr,mode?x+3*p.target:nullptr,
                         p.scale,8.f,.4f,maps?maps+start[i]:nullptr);
    }
    return 0;
}
