#include "Replay.h"
#include "Network.hpp"
#include "Policy.hpp"
#include "Sample.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>
#include <stdexcept>

using namespace mf;
namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point from) {
    return std::chrono::duration<double,std::milli>(Clock::now()-from).count();
}

void check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

// Each key is its own node. The list goes from least to most recently used.
// The fixed capacity is simulated. No actual expert data is read or reserved.
struct Cache {
    struct Node { int prev=-1, next=-1, slot=-1; bool pinned=false; };
    std::vector<Node> nodes = std::vector<Node>(P);
    std::vector<int> keys;
    unsigned cursor=0;
    int oldest=-1, newest=-1;
    void remove(int key) {
        Node& x = nodes[key];
        if (x.prev<0) oldest=x.next; else nodes[x.prev].next=x.next;
        if (x.next<0) newest=x.prev; else nodes[x.next].prev=x.prev;
        x = {};
    }
    void touch(int key, int slot) {
        if (nodes[key].slot>=0) remove(key);
        nodes[key] = {newest,-1,slot,true};
        keys[slot]=key;
        if (newest<0) oldest=key; else nodes[newest].next=key;
        newest=key;
    }
    void fill(const float *ranking, int slots) {
        keys.resize(P);
        std::iota(keys.begin(),keys.end(),0);
        std::stable_sort(keys.begin(),keys.end(),[ranking](int a,int b){return ranking[a]<ranking[b];});
        keys.resize(slots);
        // As in a one-pass Strata fill, assign physical slots in file order
        // (layer, expert) while preserving initial LRU order by popularity.
        auto ranked=keys;
        std::sort(keys.begin(),keys.end());
        for (auto it=ranked.rbegin(); it!=ranked.rend(); ++it) {
            const int slot=int(std::lower_bound(keys.begin(),keys.end(),*it)-keys.begin());
            touch(*it,slot);
            nodes[*it].pinned=false;
        }
    }
    int access(const std::vector<uint16_t>& ids, const float *scores) {
        int misses=0;
        for (size_t start=0, end; start<ids.size(); start=end) {
            end=start;
            while (end<ids.size() && ids[end]/512==ids[start]/512) {
                nodes[ids[end]].pinned=true;
                ++end;
            }
            for (size_t j=start; j<end; ++j) {
                int slot=nodes[ids[j]].slot;
                if (slot<0) {
                    int v=oldest;
                    while (v>=0 && nodes[v].pinned) v=nodes[v].next;
                    check(v>=0, "Cache too small for one layer.");
                    slot=choose(nodes[v].slot,int(keys.size()),cursor,scores,[this](int s) {
                        return nodes[keys[s]].pinned ? -2 : keys[s];
                    });
                    remove(keys[slot]);
                    ++misses;
                }
                touch(ids[j],slot);
            }
            for (size_t j=start; j<end; ++j) nodes[ids[j]].pinned=false;
        }
        return misses;
    }
};
} // namespace

struct MFReplay {
    std::unique_ptr<MFForecaster, decltype(&mf_close)> engine;
    Sample sample;
    Cache baseline, forecast;
    Floats scores=Floats(P);
    MFSnapshot stats{};
    MFReplay(const char *model, const char *trace, int backend, int slots)
        : engine(mf_open(model,backend), mf_close), sample(trace) {
        if (!engine) throw std::runtime_error(mf_error());
        check(slots>=512 && slots<=P, "Capacity must be between 512 and 24,576 experts.");
        stats.total=sample.total;
        stats.slots=slots;
        stats.backend=std::strncmp(mf_backend(engine.get()),"Metal",5)==0 ? MF_METAL : MF_ACCELERATE;
        baseline.fill(mf_ranking(engine.get()),slots);
        forecast=baseline;
    }
    void advance() {
        sample.advance();
        const auto& ids=sample.ids;
        // The just-read hidden state is not available for this window's choices.
        // As in the stream adapter, disregard old scores on a new request.
        stats.lookups+=ids.size();
        stats.baseline_reads+=baseline.access(ids,nullptr);
        bool haveHistory=stats.windows>0 && !sample.first;
        stats.forecast_reads+=forecast.access(ids,haveHistory ? scores.data() : nullptr);
        auto before=Clock::now();
        auto ranges=mf_step(engine.get(),ids.data(),sample.counts.data(),ids.size(),sample.rows,
                            sample.hasHidden ? sample.ctx.data() : nullptr,sample.first);
        if (!ranges) throw std::runtime_error(mf_error());
        for (int key=0; key<P; ++key) scores[key]=reuse(ranges+4*key);
        stats.prediction_ms+=ms(before);
        ++stats.windows;
    }
};

extern "C" MFReplay *mf_replay_open(const char *model, const char *trace, int backend, int slots) {
    try {
        check(trace, "Missing sample path.");
        return new MFReplay(model,trace,backend,slots);
    } catch(const std::exception& e) { errorText=e.what(); return nullptr; }
}
extern "C" const char *mf_replay_backend(const MFReplay *r) { return r ? mf_backend(r->engine.get()) : ""; }
extern "C" int mf_advance(MFReplay *r, int limit, MFSnapshot *out) {
    try {
        check(r && out && limit>0, "Invalid replay arguments.");
        auto before=Clock::now();
        while (limit-- > 0 && r->stats.windows < r->stats.total) r->advance();
        r->stats.elapsed_ms+=ms(before);
        *out=r->stats;
        return r->stats.windows==r->stats.total;
    } catch(const std::exception& e) { errorText=e.what(); return -1; }
}
extern "C" void mf_replay_close(MFReplay *r) { delete r; }
