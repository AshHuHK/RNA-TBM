#include <stdio.h>
#include "search3d_v2.h"
int main(void){
    uint64_t sz[5],expect[]={sizeof(UaPair),sizeof(S3Pose),sizeof(S3Result),sizeof(S3Fine),sizeof(S3Stats)};
    if(s3_abi(sz)!=1)return 1;
    for(int i=0;i<5;i++){
        if(sz[i]!=expect[i])return 2;
        printf("%llu ",(unsigned long long)sz[i]);
    }
    float x[]={0,0,0,1,0,0,0,1,0};
    UaPair p={0,0,3,3,1.0f/(.3f*.3f)};
    S3Stats st;
    S3Result r;
    S3Fine f;
    int w[3],history[36],fm[3];
    S3Pose poses[12];
    double score;
    void *ctx=s3_create();
    int rc=s3_run(ctx,3,x,NULL,1,&p,3,0,4,&score,&r,w,history,poses,&f,fm,&st);
    s3_destroy(ctx);
    if(rc){fprintf(stderr,"%s\n",s3_error());return 3;}
    if(st.wide!=1||score!=1||f.tm!=1||f.best!=-1||w[2]!=2||fm[1]!=1)return 4;
    puts("C11 ABI PASS");
    return 0;
}
