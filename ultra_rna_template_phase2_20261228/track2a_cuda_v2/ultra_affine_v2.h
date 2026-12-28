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
    double host_ms, alloc_ms, upload_ms, exec_ms, download_ms;
    double check_ms, forward_ms, traceback_ms;
    uint64_t device, host, used, chunks, fallbacks, grows, transferred;
} Stats;
const char *ua_error(void);
void *ua_create(int pinned);
int ua_destroy(void *context);
int ua_register(void *context,void *source,uint64_t bytes);
/* For mode 1, bases counts FP32 elements. Pass NULL pairs and supply int64
 * element offsets[count+1], int32 lengths n[count],m[count]. For 0/2 pass
 * pairs and NULL offsets, n and m. Outputs borrowed until next run or destroy.
 * Use one context per caller. Output pointers must not alias input storage. */
int ua_run(void *context, int mode, int trace, int count, int64_t bases, const void *bank,
           const UaPair *pairs, const int64_t *offsets,const int *n,const int *m,
           uint64_t chunk_bytes, float **scores, int **maps, Stats *stats);
#ifdef __cplusplus
}
#endif
