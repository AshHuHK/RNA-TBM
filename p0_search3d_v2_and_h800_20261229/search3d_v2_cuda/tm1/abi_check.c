#include <stdio.h>
#include "search3d_v2_tm1.h"
int main(void){
    uint64_t sz[5],expect[]={sizeof(UaPair),sizeof(TM1Pose),sizeof(TM1Result),sizeof(TM1Fine),sizeof(TM1Stats)};
    if(tm1_abi(sz)!=2)return 1;
    for(int i=0;i<5;i++){
        if(sz[i]!=expect[i])return 2;
        printf("%llu ",(unsigned long long)sz[i]);
    }
    float x[]={0,0,0,1,0,0,0,1,0};
    UaPair p={0,0,3,3,1.0f/(.3f*.3f)};
    TM1Stats st;
    TM1Result r;
    TM1Fine f;
    int w[3],history[54],fm[3];
    TM1Pose poses[18];
    double score;
    void *ctx=tm1_create();
    int rc=tm1_run(ctx,3,x,NULL,1,&p,3,0,4,&score,&r,w,history,poses,&f,fm,&st);
    tm1_destroy(ctx);
    if(rc){fprintf(stderr,"%s\n",tm1_error());return 3;}
    if(st.wide!=1||score!=1||f.tm!=1||f.best!=-1||w[2]!=2||fm[1]!=1)return 4;
    puts("C11 ABI PASS");
    return 0;
}
