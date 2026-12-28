// Optional baseline. Parallelize independent, similarly sized pairs in 16 FP32 lanes.
// No alternate substitution or fixed point conversion. Groups never mix queries.
#include "ultra_affine.h"
#include <immintrin.h>
#include <algorithm>
#include <numeric>
#include <vector>
#include <cstring>
#include <tuple>

namespace {
struct Edges {__mmask16 vertical, horizontal, vext, hext;};
struct Group {int start, stop;};
struct alignas(64) Scratch {
    alignas(64) unsigned char symbols[768][16];
    __m512 h[769],v[769];
    std::vector<Edges> trace;
};

template<bool Trace>
void run(Group g, const UaPair* p, const unsigned char *bank, const int *order,
         const int *offsets, float *score, int *out, Scratch& a) {
    int lanes=g.stop-g.start, maxm=p[order[g.stop-1]].m;
    UaPair q=p[order[g.start]];
    if constexpr(Trace) a.trace.resize(size_t(q.n)*maxm);
    // Padding is on the right. No padding can affect a valid cell.
    std::memset(a.symbols,0,size_t(maxm)*16);
    for (int lane=0;lane<lanes;lane++) {
        UaPair t=p[order[g.start+lane]];
        for (int j=0;j<t.m;++j) a.symbols[j][lane]=bank[t.target+j];
    }
    const __m512 bad=_mm512_set1_ps(-1.e12f), ext=_mm512_set1_ps(.4f), open=_mm512_set1_ps(8.f);
    const __m512 match=_mm512_set1_ps(2.f), miss=_mm512_set1_ps(-1.5f);
    a.h[0]=_mm512_setzero_ps();
    for(int j=1;j<=maxm;j++) {
        a.h[j]=_mm512_set1_ps(-8.f-.4f*(j-1));
        a.v[j]=bad;
    }
    for(int i=0;i<q.n;i++) {
        const unsigned char base=bank[q.query+i];
        const __m512i x=_mm512_set1_epi32(base=='N' ? -1 : int(base));
        __m512 diag=a.h[0],gap=bad,left=_mm512_set1_ps(-8.f-.4f*i);
        a.h[0]=left;
        for(int j=1;j<=maxm;j++) {
            const __m512 old=a.h[j];
            const __m512 vi=_mm512_sub_ps(a.v[j],ext), vo=_mm512_sub_ps(old,open);
            const __m512 hi=_mm512_sub_ps(gap,ext), ho=_mm512_sub_ps(left,open);
            const __m512 vertical=_mm512_max_ps(vo,vi);
            a.v[j]=vertical;
            gap=_mm512_max_ps(ho,hi);
            const __m128i y=_mm_load_si128(reinterpret_cast<const __m128i*>(a.symbols[j-1]));
            const __mmask16 same=_mm512_cmpeq_epi32_mask(x,_mm512_cvtepu8_epi32(y));
            const __m512 f=_mm512_add_ps(diag,_mm512_mask_blend_ps(same,miss,match));
            const __m512 best=_mm512_max_ps(vertical,f);
            if constexpr(Trace) {
                a.trace[size_t(i)*maxm+j-1]={
                    _mm512_cmp_ps_mask(vertical,f,_CMP_GT_OQ),
                    _mm512_cmp_ps_mask(gap,best,_CMP_GT_OQ),
                    _mm512_cmp_ps_mask(vi,vo,_CMP_GE_OQ),
                    _mm512_cmp_ps_mask(hi,ho,_CMP_GE_OQ)};
            }
            diag=old;
            left=_mm512_max_ps(gap,best);
            a.h[j]=left;
        }
    }
    for(int lane=0;lane<lanes;lane++) {
        const int idx=order[g.start+lane],m=p[idx].m,bit=1<<lane;
        alignas(64) float terminal[16];
        _mm512_store_ps(terminal,a.h[m]);
        score[idx]=terminal[lane];
        if constexpr(Trace) {
            int *map=out+offsets[idx];
            int i=q.n,j=m,state=0;
            while(i>0 && j>0) {
                Edges d=a.trace[size_t(i-1)*maxm+j-1];
                if(!state) state=(d.horizontal&bit)?2:((d.vertical&bit)?1:0);
                if(state==1) {map[--i]=-1;if(!(d.vext&bit)) state=0;}
                else if(state==2) {--j;if(!(d.hext&bit)) state=0;}
                else map[--i]=--j;
            }
            while(i>0) map[--i]=-1;
        }
    }
}
}

extern "C" int ua_avx(int mode,int bases,const unsigned char *bank,int count,const UaPair *p,
                      float *scores,int *maps,int workers) {
    if(mode || bases<=0 || !bank || count<=0 || !p || !scores || (workers!=1&&workers!=4))return -1;
    std::vector<int> offsets(count),order(count);
    std::iota(order.begin(),order.end(),0);
    int64_t n=0;
    for(int i=0;i<count;++i) {
        if (p[i].n<1 || p[i].n>8192 || p[i].m<1 || p[i].m>768 || p[i].query<0 || p[i].target<0
            || p[i].query>bases-p[i].n || p[i].target>bases-p[i].m) return -2;
        offsets[i]=int(n);
        n+=p[i].n;
        if(n>INT32_MAX)return -3;
    }
    std::sort(order.begin(),order.end(),[p](int i,int j){
        return std::tie(p[i].query,p[i].n,p[i].m,i)<std::tie(p[j].query,p[j].n,p[j].m,j);
    });
    std::vector<Group> groups;
    for(int i=0,j;i<count;i=j) {
        j=i+1;
        while(j<count && j-i<16 && p[order[j]].query==p[order[i]].query && p[order[j]].n==p[order[i]].n)
            j++;
        groups.push_back({i,j});
    }
    #pragma omp parallel num_threads(workers) if(workers>1)
    {
        Scratch a;
        #pragma omp for schedule(dynamic,1)
        for(int id=0; id<int(groups.size()); ++id) {
            if(maps) run<true>(groups[id],p,bank,order.data(),offsets.data(),scores,maps,a);
            else run<false>(groups[id],p,bank,order.data(),offsets.data(),scores,maps,a);
        }
    }
    return 0;
}
