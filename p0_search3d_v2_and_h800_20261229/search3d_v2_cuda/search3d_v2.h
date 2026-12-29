#pragma once
#include <stdint.h>
#include "ultra_affine_v2.h"
#ifdef __cplusplus
extern "C" {
#endif
/* All offsets and map values are zero-based compact residue indices.
 * Pose stores three columns of the row-vector rotation followed by translation.
 * DP scores are float32. TM is evaluated on the corresponding refitted pose.
 * Callers own all host buffers. Caller order preserved across internal chunks.
 */
typedef struct { double r0[3],r1[3],r2[3],t[3]; } S3Pose;
typedef struct {
    double tm[12];
    S3Pose pose;
    double orthogonal_error,det_error;
    float dp[12];
    uint8_t status[16]; /* four initial fits followed by twelve refits */
    int32_t best,matched;
} S3Result;
typedef struct {
    S3Pose pose;
    double tm;
    int32_t best,matched; /* -1 incumbent or 4*seed+step */
    uint8_t skip[12],fit_status[48];
    int32_t start_q[12],start_t[12],length[12];
    double values[48]; /* -1 for skipped seeds */
} S3Fine;
typedef struct {
    uint64_t arena_bytes,trace_bytes,device_used_bytes,chunks,fast,wide,checkpoint_replays,prefix_replays,serialized,shrunk,transferred,context_bytes;
    uint64_t valid_pairs,peak_edge_bytes,min_pose_group,max_pose_group;
} S3Stats;
void *s3_create(void);
void s3_destroy(void *);
const char *s3_error(void);
int s3_abi(uint64_t *sizes); /* writes sizeof(pair,pose,result,fine,stats), returns 1 */
/* flags: bit0 force_tiled, bit1 refine, bit2 force no checkpoint storage.
 * trace_limit=0 defaults to 8GiB, pose_group in {1,2,4}.
 * xyz is bases*3 floats. orig nullable int32[bases], strictly increasing in each slice.
 * scores [count] required. Remaining outputs nullable.
 * coarse[count], winner[sum(n)], history[12,sum(n)], scored_pose[12,count],
 * fine[count], fine_winner[sum(n)]. No host calls from any device kernel.
 * rc=0 success, otherwise s3_error() holds diagnostic. Discard outputs on failure.
 */
int s3_run(void *ctx,int bases,const float *xyz,const int32_t *orig,int count,const UaPair *pairs,
           uint32_t flags,uint64_t trace_limit,int pose_group,double *scores,
           S3Result *coarse,int32_t *winner,int32_t *history,S3Pose *scored_pose,
           S3Fine *fine,int32_t *fine_winner,S3Stats *stats);
#ifdef __cplusplus
}
#endif
