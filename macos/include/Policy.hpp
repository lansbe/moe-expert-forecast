#pragma once
#include "Forecast.h"
#include <algorithm>

namespace mf {
// A miss starts with the oldest eligible slot. Also inspect a rotating block
// in physical slot order (not consecutive ages). This lets low-value, recently
// touched experts compete for eviction without a heap or a scan of the arena.
inline constexpr int candidates = 32;
inline float reuse(const float *ranges) {
    return ranges[0] + ranges[1] * 0.5f + ranges[2] * 0.125f;
}

// keyAt returns -2 for an ineligible slot and -1 for an empty one.
// 'oldest' has already passed the caller's class, I/O and pin checks.
template<class KeyAt>
int choose(int oldest, int size, unsigned& cursor, const float *scores, KeyAt keyAt) {
    if (oldest < 0 || !scores || size < 2) return oldest;
    int best = oldest;
    int key = keyAt(best);
    if (key < 0) return oldest;
    float low = scores[key];
    for (int n=0; n<std::min(size,candidates); ++n) {
        if (cursor >= unsigned(size)) cursor=0;
        const int slot = int(cursor++);
        int other = keyAt(slot);
        if (other == -1) return slot;
        if (other >= 0 && scores[other] < low) {
            low = scores[other];
            best = slot;
        }
    }
    return best;
}
} // namespace mf
