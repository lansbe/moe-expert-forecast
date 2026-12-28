#pragma once
#include "Forecast.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct MFReplay MFReplay;

typedef struct {
    int windows, total, slots, backend;
    int64_t lookups, baseline_reads, forecast_reads;
    double prediction_ms, elapsed_ms;
} MFSnapshot;

// Given a compact trace (make sample), run LRU and learned eviction together.
// Start a fresh replay when changing backend or cache capacity.
MFReplay *mf_replay_open(const char *model, const char *trace, int backend, int slots);
const char *mf_replay_backend(const MFReplay *r);
// 0 = more windows, 1 = complete, -1 = error. 'limit' is the size of this batch.
int mf_advance(MFReplay *r, int limit, MFSnapshot *result);
void mf_replay_close(MFReplay *r);

#ifdef __cplusplus
}
#endif
