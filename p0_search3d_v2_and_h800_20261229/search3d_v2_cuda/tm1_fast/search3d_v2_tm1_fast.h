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
typedef struct { double r0[3],r1[3],r2[3],t[3]; } TM1Pose;
typedef struct {
    double tm[18];
    TM1Pose pose;
    double orthogonal_error,det_error;
    float dp[18];
    uint8_t status[24]; /* six initial fits followed by eighteen IRLS refits */
    int32_t best,matched;
} TM1Result;
typedef struct {
    TM1Pose pose;
    double tm;
    int32_t best,matched; /* -1 incumbent or 4*seed+step */
    uint8_t skip[12],fit_status[48];
    int32_t start_q[12],start_t[12],length[12];
    double values[48]; /* -1 for skipped seeds */
} TM1Fine;
typedef struct {
    uint64_t arena_bytes,trace_bytes,device_used_bytes,chunks,fast,wide,checkpoint_replays,prefix_replays,serialized,shrunk,transferred,context_bytes;
    uint64_t valid_pairs,peak_edge_bytes,min_pose_group,max_pose_group;
} TM1Stats;
void *tm1f_create(void);
void tm1f_destroy(void *);
const char *tm1f_error(void);
int tm1f_abi(uint64_t *sizes); /* writes sizeof(pair,pose,result,fine,stats), returns 3 */
/* flags: bit0 force_tiled, bit1 refine, bit2 force no checkpoint storage.
 * bit3 save coarse state to the context. Bit4 run fine only by cache_index.
 * cache_index contains count source indices from the last saved bank.
 * Resume requires bit1, disallows history, scored_pose and bit3.
 * trace_limit=0 defaults to 8GiB, pose_group in {1,2,3,4,6}.
 * xyz is bases*3 floats. orig nullable int32[bases], strictly increasing in each slice.
 * scores [count] required. Remaining outputs nullable.
 * coarse[count], winner[sum(n)], history[18,sum(n)], scored_pose[18,count],
 * fine[count], fine_winner[sum(n)]. No host calls from any device kernel.
 * rc=0 success, otherwise tm1f_error() holds diagnostic. Discard outputs on failure.
 */
int tm1f_run(void *ctx,int bases,const float *xyz,const int32_t *orig,int count,const UaPair *pairs,
           uint32_t flags,uint64_t trace_limit,int pose_group,double *scores,
           TM1Result *coarse,int32_t *winner,int32_t *history,TM1Pose *scored_pose,
           TM1Fine *fine,int32_t *fine_winner,TM1Stats *stats,const int32_t *cache_index);
#ifdef __cplusplus
}
#endif
