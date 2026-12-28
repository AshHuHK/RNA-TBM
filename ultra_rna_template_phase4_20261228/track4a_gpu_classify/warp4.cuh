// Phase 2 v2. Only two additional activity guards.
constexpr int W = 32, WPB = 4;
constexpr float BAD = -1.e12f, OPEN = 8.f, EXT = .4f;
struct Task {
    UaPair p;
    int out, map;
    uint64_t history, matrix;
};
static_assert(sizeof(Task)==48 && sizeof(UaPair)==20, "ABI");
__device__ __forceinline__ float border(int steps) {
    return steps ? -OPEN - EXT * (steps-1) : 0.f;
}

// Cells for a warp step are contiguous. For a cell (i,j), using zero-based
// indices, its step is i+floor(j/K). Extra columns are only downstream of
// the real columns. There is no path from the padding into a valid cell.
template<int K, int Mode, bool Trace>
__global__ void advance(const Task *__restrict__ jobs, int count,
                        const void *__restrict__ bank, float *__restrict__ scores,
                        unsigned char *__restrict__ history, const unsigned char* stopped) {
    constexpr bool XYZ = Mode==2;
    int lane = threadIdx.x % W;
    int job = blockIdx.x * WPB + threadIdx.x / W;
    if (job >= count) return;
    Task task = jobs[job]; if (stopped[task.out]) return;
    const int n = task.p.n, m = task.p.m, start = lane*K;
    const int last = (m-1)/K;
    const float3 *coords = static_cast<const float3*>(bank);
    const unsigned char *seq = static_cast<const unsigned char*>(bank);
    float h[K], v[K];
    using T = typename std::conditional<XYZ, float3, unsigned char>::type;
    T y[K];
    #pragma unroll
    for (int r = 0; r < K; ++r) {
        h[r] = border(start+r+1);
        v[r] = BAD;
        const int col = task.p.target + min(start+r,m-1);
        if constexpr(XYZ) y[r] = coords[col];
        else if constexpr(Mode==0) y[r] = seq[col];
    }
    float right=BAD, gap=BAD, corner=border(start);
    for (int step = 0; step < n+last; ++step) {
        // The previous lane computed this row's left boundary one step ago.
        float left = __shfl_up_sync(0xffffffff, right, 1);
        float horizontal = __shfl_up_sync(0xffffffff, gap, 1);
        int i = step-lane;
        if ((unsigned)i >= (unsigned)n || lane>last) continue;
        if (!lane) {left=border(i+1); horizontal=BAD;}
        float diag=corner;
        corner=left;
        T x;
        if constexpr(XYZ) x=coords[task.p.query+i];
        else if constexpr(Mode==0) x=seq[task.p.query+i];
        unsigned char *dst=nullptr;
        if constexpr(Trace) dst=history + task.history + step*(W*K) + start;
        unsigned word=0;
        #pragma unroll
        for (int r=0; r<K; ++r) {
            const float old=h[r], vi=v[r]-EXT, vo=old-OPEN;
            const float hi=horizontal-EXT, ho=left-OPEN;
            unsigned tr=(vi>=vo ? 4u : 0u) | (hi>=ho ? 8u : 0u);
            const float vertical=vi < vo ? vo : vi;
            horizontal=hi < ho ? ho : hi;
            float s;
            if constexpr(XYZ) {
                const float u=x.x-y[r].x, w=x.y-y[r].y, z=x.z-y[r].z;
                s=1.f/(1.f+(u*u+w*w+z*z)*task.p.scale)-.075f;
            } else if constexpr(Mode==1) {
                const uint64_t at=task.matrix+uint64_t(i)*m+min(start+r,m-1);
                s=static_cast<const float*>(bank)[at];
            } else {
                s=(x==y[r] && x!='N') ? 2.f : -1.5f;
            }
            float best=diag+s;
            unsigned side=0;
            if (vertical>best) {best=vertical; side=1;}
            if (horizontal>best) {best=horizontal; side=2;}
            v[r]=vertical;
            diag=old;
            h[r]=left=best;
            if constexpr(Trace) {
                word |= (tr|side) << (8*(r%4));
                if constexpr(K==1) *dst=(unsigned char)word;
                else if constexpr(K==2) {
                    if (r==1) *reinterpret_cast<uint16_t*>(dst)=(uint16_t)word;
                } else if ((r%4)==3) {
                    reinterpret_cast<unsigned*>(dst)[r/4]=word;
                    word=0;
                }
            }
        }
        right=left;
        gap=horizontal;
    }
    if (lane==last) {
        float answer=BAD;
        #pragma unroll
        for (int r=0; r<K; ++r) if (start+r==m-1) answer=h[r];
        scores[task.out]=answer;
    }
}

// Independent traceback, one thread per pair. Explicitly assign every
// query position on both diagonal and vertical moves and at the leading gap.
template<int K>
__global__ void backtrack(const Task *__restrict__ jobs, int count,
                          const unsigned char *__restrict__ history,
                          int *__restrict__ maps, const unsigned char* stopped) {
    int job=blockIdx.x*blockDim.x+threadIdx.x;
    if (job>=count) return;
    Task t=jobs[job]; if (stopped[t.out]) return;
    const unsigned char *p=history+t.history;
    int *out=maps+t.map;
    int i=t.p.n, j=t.p.m, state=0;
    while (i>0 && j>0) {
        unsigned code=p[(i-1+(j-1)/K)*(W*K)+j-1];
        if (!state) state=code&3;
        if (state==1) {
            out[--i]=-1;
            if (!(code&4)) state=0;
        } else if (state==2) {
            --j;
            if (!(code&8)) state=0;
        } else {
            out[--i]=--j;
        }
    }
    while(i>0) out[--i]=-1;
}

