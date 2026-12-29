#include "search3d_v2_tm1_fast.h"
#include "short_warp.cuh"
#include "rigid_math.h"
#include <limits>
#include <memory>
#include <cstring>
#include "wide.cuh"
#include "stages.cuh"
#include "fine.cuh"
namespace {
using namespace fit;
using u64=uint64_t;
constexpr u64 GiB=1ull<<30;
constexpr u64 MAX_DEVICE=12*GiB,MAX_TRACE=8*GiB;
static_assert(sizeof(TM1Result)==sizeof(Result) && sizeof(Pose)==sizeof(TM1Pose),"result ABI");
static_assert(sizeof(size_t)==8,"64-bit host required");
[[noreturn]] void resource(const char* msg){throw std::runtime_error(std::string("RESOURCE_EXHAUSTED: ")+msg);}
u64 add64(u64 a,u64 b){if(a>UINT64_MAX-b)resource("sum");return a+b;}
u64 mul64(u64 a,u64 b){if(a && b>UINT64_MAX/a)resource("product");return a*b;}
u64 pad(u64 a){return add64(a,255)&~u64(255);}
int divup(int a,int b){return (a-1)/b+1;}
struct Device {
    unsigned char *ptr=nullptr;
    u64 size=0;
    Result *winners=nullptr;
    int *paths=nullptr;
    std::vector<Point> raw_bank;
    std::vector<int> raw_index;
    std::vector<UaPair> raw_pairs;
    std::vector<u64> offsets;
    bool ready=false;
    void discard(){
        ready=false;
        if(winners)cudaFree(winners);
        winners=nullptr;paths=nullptr;
        raw_bank.clear();raw_index.clear();raw_pairs.clear();offsets.clear();
    }
    ~Device(){discard();if(ptr)cudaFree(ptr);}
    void setup(const Point *xyz,int bases,const int *orig,int count,const UaPair *pairs,u64 total,TM1Stats& stats){
        discard();
        u64 used=mul64(count,sizeof(Result));
        u64 bytes=add64(pad(used),pad(mul64(total,sizeof(int))));
        u64 cap=available(stats);
        if(bytes>=cap)resource("coarse cache");
        if(size>cap-bytes){CHECK(cudaFree(ptr));size=0;ptr=nullptr;}
        if(cudaMalloc(&winners,bytes)!=cudaSuccess)resource("coarse cache allocation");
        paths=reinterpret_cast<int*>(reinterpret_cast<unsigned char*>(winners)+pad(used));
        raw_bank.assign(xyz,xyz+bases);
        if(orig)raw_index.assign(orig,orig+bases);
        raw_pairs.assign(pairs,pairs+count);
        u64 off=0;
        for(int i=0;i<count;i++){offsets.push_back(off);off=add64(off,pairs[i].n);}
    }
    void verify(const Point *xyz,const int *orig,int count,const UaPair *pairs,const int *indices){
        require(ready&&winners&&indices,"no valid coarse cache");
        require(bool(orig)==!raw_index.empty(),"cached mask mismatch");
        for(int i=0;i<count;i++){
            int k=indices[i];
            require(k>=0 && unsigned(k)<raw_pairs.size(),"bad cache index");
            UaPair lhs=pairs[i],rhs=raw_pairs[k];
            require(lhs.n==rhs.n && lhs.m==rhs.m && lhs.scale==rhs.scale,"cached shape/scale mismatch");
            for(int side=0;side<2;side++){
                int a=side?lhs.target:lhs.query,b=side?rhs.target:rhs.query;
                size_t m=side?lhs.m:lhs.n;
                require(!std::memcmp(xyz+a,raw_bank.data()+b,m*sizeof(Point)),"cached points mismatch");
                if(orig)require(!std::memcmp(orig+a,raw_index.data()+b,m*sizeof(int)),"cached index mismatch");
            }
        }
    }
    u64 available(TM1Stats &stats){
        size_t avail,total;
        CHECK(cudaMemGetInfo(&avail,&total));
        const u64 used=total-avail;
        stats.device_used_bytes=std::max(stats.device_used_bytes,used);
        u64 other=used>size?used-size:0;
        stats.context_bytes=std::max(stats.context_bytes,other);
        u64 cap=std::min(MAX_DEVICE,u64(total));
        if(other+(128ull<<20)>=cap)resource("context and safety margin");
        return cap-other-(128ull<<20);
    }
    void reserve(u64 need,TM1Stats& stats){
        if(need>size){
            if(ptr){CHECK(cudaFree(ptr));size=0;ptr=nullptr;}
            if(cudaMalloc(&ptr,need)!=cudaSuccess)resource("cudaMalloc");
            size=need;
        }
        stats.arena_bytes=std::max(stats.arena_bytes,size);
        if(available(stats)<size)resource("device limit changed");
    }
};
struct Layout {
    unsigned char *p;
    u64 n=0;
    template<typename T>T* get(u64 size){
        if(!size)return nullptr;
        u64 off=n;
        n=add64(n,pad(mul64(size,sizeof(T))));
        return p?reinterpret_cast<T*>(p+off):nullptr;
    }
};
struct Args {
    const Point *bank;
    const int *orig;
    const UaPair *pairs;
    int count,bases;
    u64 nn;
    bool force,fine,prefix;
    double *scores;
    TM1Result *result;
    int *win,*hist;
    TM1Pose *poses;
    TM1Fine *out;
    int *fin;
    bool save_state;
    const int *index;
};
struct Plan {
    int count=0,g=1,nb=0,nn=0;
    int freq[groups+1]={},start[groups+1]={};
    int nr=0,nc=0,strip=0;
    u64 edges=0,save=0,hist=0,total=0;
    bool force=false;
    StageView v{};
    Edge *front,*saved;
    Back *back;
    unsigned char *trace;
    int *err;
    u64 allocate(unsigned char *p,const Args& a){
        Layout m{p};
        const u64 slots=mul64(count,g),cells=mul64(nn,g);
        v.count=count;v.nbases=nb;v.nn=nn;
        v.bank=m.get<Point>(add64(nb,cells));
        v.orig=m.get<int>(a.orig?nb:0);
        v.entry=m.get<Entry>(count);
        v.tasks=m.get<Task>(slots);
        v.pose=m.get<Pose>(slots);
        v.local=m.get<Result>(slots);
        v.coarse=m.get<Result>(count);
        v.dp=m.get<float>(slots);
        v.finish=m.get<Last>(slots);
        v.weights=m.get<double>(cells);
        v.path=m.get<int>(cells);
        v.winner=m.get<int>(nn);
        v.finalmap=m.get<int>(cells);
        v.answer=m.get<int>(a.fine?nn:0);
        v.fine=m.get<TM1Fine>(a.fine?count:0);
        v.seed=m.get<Seed>(a.fine?mul64(count,12):0);
        v.tm=m.get<double>(count);
        v.history=m.get<int>(a.hist?mul64(nn,18):0);
        v.pose_hist=m.get<Pose>(a.poses?mul64(count,18):0);
        back=m.get<Back>(slots);
        err=m.get<int>(1);
        front=m.get<Edge>(edges);
        saved=m.get<Edge>(save);
        trace=m.get<unsigned char>(hist);
        return m.n;
    }
    int route(UaPair p)const{return force||p.n>8192?groups:bucket(p.m);}
    u64 dirs(UaPair p)const{
        int b=route(p);
        if(b<groups)return mul64(u64(p.n)+31,W*width[b]);
        return mul64(mul64(std::min(strip,divup(p.n,R)),divup(p.m,C)),TILE);
    }
    bool make(const Args& a,int begin,int num,int gp,u64 cap,u64 limit,bool small){
        *this=Plan{};
        count=num;g=gp;force=a.force||small;
        u64 base=0,n=0;
        for(int i=begin;i<begin+count;i++){
            UaPair p=a.pairs[i];
            int b=route(p);
            ++freq[b];
            n=add64(n,p.n);base=add64(base,add64(p.n,p.m));
            if(b==groups){
                int r=divup(p.n,R),c=divup(p.m,C);
                nr=std::max(nr,r);nc=std::max(nc,c);
                edges=add64(edges,mul64(2,c));
            }
        }
        if(add64(base,mul64(n,g))>INT32_MAX)return false;
        nb=int(base);nn=int(n);edges=mul64(edges,g);
        for(int b=1;b<=groups;b++)start[b]=start[b-1]+g*freq[b-1];
        u64 before=allocate(nullptr,a);
        if(before>=cap)return false;
        u64 avail=std::min(limit,cap-before);
        strip=nr;
        if(small){
            u64 per=mul64(nc,TILE),rows=avail/per;
            if(!rows)return false;
            strip=int(std::min(rows,u64(nr)));
            if(strip<nr && !a.prefix){
                u64 checkpoints=mul64((nr-1)/strip,nc);
                if(pad(mul64(checkpoints,sizeof(Edge)))<=cap-before-strip*per)
                    save=checkpoints;
            }
        }
        for(int i=begin;i<begin+count;i++){
            u64 f=dirs(a.pairs[i]);
            if(f>avail/g)return false;
            if(hist>avail-g*f)return false;
            hist=add64(hist,g*f);
        }
        total=allocate(nullptr,a);
        return total<=cap && hist<=limit;
    }
};
template<int K>
void fast_path(StageView& v,int start,int count,unsigned char *trace) {
    if(!count)return;
    advance<K,2,true><<<divup(count,WPB),128>>>(v.tasks+start,count,v.bank,v.finish,trace);
    CHECK(cudaGetLastError());
    backtrack<K><<<divup(count,128),128>>>(v.tasks+start,count,trace,v.path,v.finish,v.dp);
    CHECK(cudaGetLastError());
}
void align_one(Plan& p,int groups_now,TM1Stats& stats){
    StageView& v=p.v;
    if(p.freq[groups])CHECK(cudaMemset(v.finish,0,mul64(mul64(p.count,groups_now),sizeof(Last))));
    #define DO(i,K) fast_path<K>(v,p.start[i],p.freq[i]*groups_now,p.trace)
    DO(0,1);DO(1,2);DO(2,4);DO(3,8);DO(4,16);DO(5,24);
    #undef DO
    int cnt=p.freq[groups]*groups_now;
    if(!cnt)return;
    Task *jobs=v.tasks+p.start[groups];
    int nband=divup(p.nr,p.strip);
    for(int band=nband-1;band>=0;--band){
        int lo=band*p.strip;
        int begin=p.saved && band<nband-1?lo:0;
        int height=std::min(p.nr,lo+p.strip)-begin;
        if(band<nband-1){
            if(p.saved)stats.checkpoint_replays++;
            else stats.prefix_replays++;
        }
        for(int d=0;d<height+p.nc-1;d++){
            int span=std::min({height,p.nc,d+1});
            u64 nw=mul64(cnt,span);
            if(nw>INT32_MAX)resource("grid");
            tiles<<<divup(int(nw),WPB),128>>>(jobs,cnt,d,span,begin,height,
                reinterpret_cast<float3*>(v.bank),p.front,p.saved,p.strip,p.trace,lo,v.finish,p.err);
            CHECK(cudaGetLastError());
        }
        walk<<<divup(cnt,128),128>>>(jobs,cnt,p.trace,v.path,lo,band<nband-1,p.back,v.finish,v.dp);
        CHECK(cudaGetLastError());
    }
}

void batch(Device& ctx,const Args& a,Plan& p,int first,u64 pos,TM1Stats& stats) {
    ctx.reserve(p.total,stats);
    if(p.allocate(ctx.ptr,a)!=p.total)resource("inconsistent allocation");
    StageView& v=p.v;
    std::vector<Entry> et(p.count);
    std::vector<Task> tasks(p.count*p.g);
    std::vector<Point> bank;
    std::vector<int> orig;
    bank.reserve(p.nb);
    if(a.orig)orig.reserve(p.nb);
    auto append=[&](int k,int n){
        bank.insert(bank.end(),a.bank+k,a.bank+k+n);
        if(a.orig)orig.insert(orig.end(),a.orig+k,a.orig+k+n);
    };
    int used[groups+1]={};
    u64 offset=0,edge=0;
    int nn=0;
    for(int i=0;i<p.count;i++){
        auto pair=a.pairs[first+i];
        int b=p.route(pair);
        int slot=p.start[b]+used[b]++;
        int q=int(bank.size());
        append(pair.query,pair.n);append(pair.target,pair.m);
        pair.query=q;pair.target=q+pair.n;
        int cache_id=a.index?a.index[first+i]:0;
        et[i]={pair,nn,slot,p.freq[b],cache_id,a.index?ctx.offsets[cache_id]:0};
        for(int g=0;g<p.g;g++){
            int index=slot+g*p.freq[b],map=nn+p.nn*g;
            auto x=pair;
            x.query=p.nb+map;
            tasks[index]={x,i+g*p.count,map,offset,edge};
            offset=add64(offset,p.dirs(pair));
            if(b==groups)edge=add64(edge,mul64(2,divup(pair.m,C)));
        }
        nn+=pair.n;
    }
    if(offset!=p.hist||edge!=p.edges||nn!=p.nn||bank.size()!=size_t(p.nb))resource("layout");
    auto up=[&](const void* d,const void* h,u64 n){
        CHECK(cudaMemcpy(const_cast<void*>(d),h,n,cudaMemcpyHostToDevice));
        stats.transferred+=n;
    };
    auto down=[&](void* h,const void* d,u64 n){
        CHECK(cudaMemcpy(h,d,n,cudaMemcpyDeviceToHost));
        stats.transferred+=n;
    };
    up(v.bank,bank.data(),bank.size()*sizeof(Point));
    if(a.orig)up(v.orig,orig.data(),orig.size()*sizeof(int));
    up(v.tasks,tasks.data(),tasks.size()*sizeof(Task));
    up(v.entry,et.data(),et.size()*sizeof(Entry));
    CHECK(cudaMemset(p.err,0,sizeof(int)));
    if(a.index){
        restore_state<<<divup(p.count,64),64>>>(v,ctx.winners,ctx.paths);
        CHECK(cudaGetLastError());
    }else for(int seed0=0;seed0<6;seed0+=p.g){
        int active=std::min(6-seed0,p.g);
        int total=p.count*active;
        init_coarse<<<divup(total,64),64>>>(v,seed0,active);
        CHECK(cudaGetLastError());
        for(int r=0;r<3;r++){
            transform<<<divup(total,WPB),128>>>(v,active);
            CHECK(cudaGetLastError());
            align_one(p,active,stats);
            update_coarse<<<divup(total,64),64>>>(v,seed0,r,active);
            CHECK(cudaGetLastError());
        }
        merge_coarse<<<divup(p.count,64),64>>>(v,seed0,active);
        CHECK(cudaGetLastError());
    }
    if(a.save_state){
        CHECK(cudaMemcpyAsync(ctx.winners+first,v.coarse,p.count*sizeof(Result),cudaMemcpyDeviceToDevice));
        CHECK(cudaMemcpyAsync(ctx.paths+pos,v.winner,p.nn*sizeof(int),cudaMemcpyDeviceToDevice));
    }
    if(a.fine){
        CHECK(cudaMemset(v.fine,0,p.count*sizeof(TM1Fine)));
        choose_seeds<<<divup(p.count,64),64>>>(v);
        CHECK(cudaGetLastError());
        for(int seed=0;seed<12;seed+=p.g){
            int active=std::min(12-seed,p.g);
            int total=p.count*active;
            init_fine<<<divup(total,64),64>>>(v,seed,active);
            CHECK(cudaGetLastError());
            for(int step=0;step<4;step++){
                transform<<<divup(total,WPB),128>>>(v,active);
                CHECK(cudaGetLastError());
                align_one(p,active,stats);
                fine_iteration<<<divup(total,64),64>>>(v,4*seed+step,active);
                CHECK(cudaGetLastError());
            }
            merge_fine<<<divup(p.count,64),64>>>(v,active);
            CHECK(cudaGetLastError());
        }
    }
    CHECK(cudaDeviceSynchronize());
    int error=0;
    down(&error,p.err,sizeof(int));
    require(!error,"cross-tile upper left corner disagreement");
    down(a.scores+first,v.tm,p.count*sizeof(double));
    if(a.result)down(a.result+first,v.coarse,p.count*sizeof(Result));
    if(a.win)down(a.win+pos,v.winner,p.nn*sizeof(int));
    if(a.out)down(a.out+first,v.fine,p.count*sizeof(TM1Fine));
    if(a.fin)down(a.fin+pos,v.answer,p.nn*sizeof(int));
    for(int s=0;s<18;s++){
        if(a.hist)down(a.hist+size_t(s)*a.nn+pos,v.history+size_t(s)*p.nn,p.nn*sizeof(int));
        if(a.poses)down(a.poses+size_t(s)*a.count+first,v.pose_hist+size_t(s)*p.count,p.count*sizeof(Pose));
    }
    if(ctx.available(stats)<ctx.size)resource("postlaunch headroom");
    stats.fast+=p.count-p.freq[groups];stats.wide+=p.freq[groups];stats.chunks++;
    stats.valid_pairs+=p.count;
    stats.trace_bytes=std::max(stats.trace_bytes,p.hist);
    stats.peak_edge_bytes=std::max(stats.peak_edge_bytes,mul64(p.edges+p.save,sizeof(Edge)));
    stats.min_pose_group=std::min(stats.min_pose_group,u64(p.g));
    stats.max_pose_group=std::max(stats.max_pose_group,u64(p.g));
}
}
extern "C" const char *tm1f_error(){return error_buf;}
extern "C" void *tm1f_create(){
    Device* ctx=nullptr;
    checked([&](){ CHECK(cudaSetDevice(0));CHECK(cudaFree(nullptr));ctx=new Device;});
    return ctx;
}
extern "C" void tm1f_destroy(void *p){delete static_cast<Device*>(p);}
extern "C" int tm1f_abi(uint64_t *s){
    if(!s)return -1;
    s[0]=sizeof(UaPair);s[1]=sizeof(TM1Pose);s[2]=sizeof(TM1Result);
    s[3]=sizeof(TM1Fine);s[4]=sizeof(TM1Stats);
    return 3;
}
extern "C" int tm1f_run(void *raw,int bases,const float *xyz,const int *orig,int count,const UaPair *pairs,
                      uint32_t flags,u64 limit,int gp,double *scores,TM1Result *coarse,int* winner,int *history,
                      TM1Pose *poses,TM1Fine *fine,int *fine_win,TM1Stats *stats,const int *index){
    error_buf[0]=0;
    return checked([&](){
        require(raw&&bases>0&&xyz&&count>0&&count<=1000000&&pairs&&scores&&stats,"bad pointers/count");
        require((flags&~31u)==0&&(gp==1||gp==2||gp==3||gp==4||gp==6||gp==12),"bad flags or pose group");
        require((flags&2)||(!fine&&!fine_win),"fine outputs in coarse mode");
        require(bool(flags&16)==bool(index),"cache index/flag mismatch");
        require(!index || ((flags&2)&&!(flags&8)&&!history&&!poses),"resume requires fine only without history");
        require(gp!=12 || index,"12-way grouping only in resume");
        *stats={};stats->min_pose_group=12;
        Device& ctx=*static_cast<Device*>(raw);
        u64 total=0;
        for(int i=0;i<count;i++){
            UaPair a=pairs[i];
            require(a.n>=3&&a.m>=3&&a.query>=0&&a.target>=0&&a.query<=bases-a.n&&
                    a.target<=bases-a.m&&std::isfinite(a.scale)&&a.scale>0,"bad pair: need n,m>=3, positive scale and in-bank ranges");
            total=add64(total,a.n);
            if(orig)for(int which=0;which<2;which++){
                int beg=which?a.target:a.query,end=beg+(which?a.m:a.n);
                require(orig[beg]>=0,"negative original index");
                for(int j=beg+1;j<end;j++)require(orig[j]>orig[j-1],"unordered original indices");
            }
        }
        for(u64 i=0;i<mul64(bases,3);i++)require(std::isfinite(xyz[i]),"nonfinite packed coordinate");
        Args a{reinterpret_cast<const Point*>(xyz),orig,pairs,count,bases,total,
               bool(flags&1),bool(flags&2),bool(flags&4),scores,coarse,winner,history,poses,fine,fine_win,bool(flags&8),index};
        if(a.save_state)ctx.setup(a.bank,bases,orig,count,pairs,total,*stats);
        else if(index)ctx.verify(a.bank,orig,count,pairs,index);
        else ctx.discard();
        limit=limit?std::min(limit,MAX_TRACE):MAX_TRACE;
        u64 pos=0;
        for(int first=0;first<count;){
            int cand=count-first,g=gp;
            Plan plan;
            u64 cap=ctx.available(*stats);
            while(!plan.make(a,first,cand,g,cap,limit,false)){
                if(cand>1){cand=(cand+1)/2;++stats->shrunk;continue;}
                if(g>1){g/=2;++stats->serialized;continue;}
                if(!plan.make(a,first,1,1,cap,limit,true))resource("minimum frontier and one trace row");
                break;
            }
            batch(ctx,a,plan,first,pos,*stats);
            first+=cand;pos+=plan.nn;
        }
        require(pos==total&&stats->valid_pairs==u64(count),"pair accounting");
        if(a.save_state)ctx.ready=true;
    });
}
