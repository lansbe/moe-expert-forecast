#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// One mutable session per serial stream. No global model, disk writes or background service.
typedef struct MFForecaster MFForecaster;
enum { MF_PAIRS=24576, MF_CONTEXT=2560, MF_RANGES=4 };
enum { MF_AUTO=0, MF_METAL=1, MF_ACCELERATE=2 };

// Errors are thread-local. The text is valid until the next call on the same thread.
const char *mf_error(void);
MFForecaster *mf_open(const char *model, int backend);
void mf_close(MFForecaster *session);
const char *mf_backend(const MFForecaster *session);
const float *mf_ranking(const MFForecaster *session);

// ids: unique ascending layer*512+expert. counts: rows that used each pair.
// hidden: 2,560 floats after the last accepted token, or NULL if unavailable.
// Returns [24576][4] expected window counts for t+1, 2..4, 5..16, 17..64.
// The session owns the returned storage until the next step. NULL indicates failure.
const float *mf_step(MFForecaster *session, const uint16_t *ids, const uint8_t *counts,
                     size_t used, int rows, const float *hidden, int new_request);

#ifdef __cplusplus
}
#endif
