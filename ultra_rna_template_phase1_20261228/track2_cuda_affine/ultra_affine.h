#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Pair offsets and lengths are in bases (mode 0) or float32 xyz triplets
 * (mode 2). Packed results are in caller order, including duplicates.
 * A NULL maps pointer requests scores only. Otherwise reserve sum(n) int32. */
typedef struct {
    int32_t query, target, n, m;
    float scale;
} UaPair;
typedef struct {
    double pack_ms, alloc_ms, upload_ms, launch_sync_ms, download_ms, release_ms;
    double forward_ms, traceback_ms;
    uint64_t bytes, free_before, free_allocated, gpu_total;
} UaStats;
int ua_gpu(int mode, int bases, const void *bank, int count, const UaPair *pairs,
           float *scores, int32_t *maps, UaStats *stats);
const char *ua_error(void);
#ifdef __cplusplus
}
#endif
