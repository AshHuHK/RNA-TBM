#pragma once
#include <cstdint>
#include <cstddef>
constexpr int MAXC=8192, MAXE=8192, MAXB=1024, MAXP=8192;
struct Packet {
    int n,count,nb,np,ne,nsp;
    float wc;
    int reserved;
    double gauss[5];
    int row[MAXC], off[MAXC], a[MAXE], b[MAXE];
    float wt[MAXE];
    double blocks[5*MAXB], pairs[3*MAXP];
};
static_assert(sizeof(Packet)==401480,"Packet");
struct Row {int64_t g,b,p,v,m,nb;}; // element offsets
struct Audit {
    float *mat; // [cor, orig, sc1, sc2]
    int32_t *paths; float *scores; uint8_t *status;
};
struct Metric {
    uint64_t sp,meta,returned,cells,hi,slot_used,assets,dev,parts;
    double h2d,compute,d2h;
};
