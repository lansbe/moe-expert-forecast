#pragma once

#include "Forecast.h"
#include "Policy.hpp"
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace mf {
// Owned by one ExpertStream. Called from the serial decode path, never by
// the SSD workers. The next window can only use a completed prediction.
class StreamForecast {
    using Session = std::unique_ptr<MFForecaster, decltype(&mf_close)>;
    Session engine{nullptr, mf_close};
    bool apply=false, observing=false, first=true, ready=false;
    int expected=0, rows=0;
    int64_t position=0, nextPosition=-1;
    uint64_t windows=0, changed=0;
    std::vector<uint8_t> usage;
    std::vector<uint16_t> ids;
    std::vector<uint8_t> counts;
    std::vector<float> states, scores;
    bool captured=false;

    void abandon() {
        observing=false;
        ready=false;
        nextPosition=-1;
    }
public:
    void configure(std::string pack, int layers, int experts, int width, int topK) {
        const char *file=std::getenv("STRATA_MAC_FORECAST");
        if (!file || !*file) return;
        const char *mode=std::getenv("STRATA_MAC_FORECAST_MODE");
        if (!mode) mode="shadow";
        if (std::strcmp(mode,"off")==0) return;
        apply=std::strcmp(mode,"apply")==0;
        if (!apply && std::strcmp(mode,"shadow")!=0) {
            std::fprintf(stderr,"Mac forecast off: expected off, shadow or apply\n");
            return;
        }
        pack=pack.substr(pack.find_last_of("/\\")+1);
        for (char& c:pack) c=char(std::tolower(static_cast<unsigned char>(c)));
        const bool repacked=pack=="unsloth-ud-q6_k_xl-metal.gguf";
        const bool named=pack.find("qwen3.8-flash-next")!=std::string::npos && pack.find("q6_k_xl")!=std::string::npos;
        if (layers!=48 || experts!=512 || width!=MF_CONTEXT || topK!=10 || !(repacked || named)) {
            std::fprintf(stderr,"Mac forecast off: requires Qwen3.8-Flash-Next Q6_K_XL and its original pack name\n");
            return;
        }
        engine.reset(mf_open(file,MF_AUTO));
        if (!engine) {
            std::fprintf(stderr,"Mac forecast off: %s\n",mf_error());
            return;
        }
        usage.resize(MF_PAIRS);
        ids.reserve(48*8*10);
        counts.reserve(48*8*10);
        states.resize(8*MF_CONTEXT);
        scores.resize(MF_PAIRS);
        std::fprintf(stderr,"Mac forecast: %s, %s, demand eviction only\n",mf_backend(engine.get()),mode);
    }

    void begin(int64_t pos, int n, bool serialDecode) {
        if (!engine) return;
        if (!serialDecode || n<1 || n>8) { abandon(); return; }
        // A prompt, a restore or a skipped commit breaks the position sequence.
        first=observing || pos!=nextPosition;
        observing=true;
        position=pos;
        rows=n;
        expected=0;
        captured=false;
        std::fill(usage.begin(),usage.end(),0);
    }

    void route(int layer, int n, int topK, const int32_t *routed) {
        if (!observing) return;
        if (layer!=expected || layer>=48 || n!=rows || topK!=10 || !routed) { abandon(); return; }
        ++expected;
        for (int i=0; i<n*topK; ++i) {
            int e=routed[i];
            if (e<0 || e>=512 || ++usage[512*layer+e]>n) { abandon(); return; }
        }
    }

    // Copy the raw float plane before drafting can reuse the activation buffer.
    void capture(const float *hidden, int n) {
        if (!observing) return;
        if (expected!=48 || n!=rows || !hidden) { abandon(); return; }
        std::memcpy(states.data(),hidden,n*MF_CONTEXT*sizeof(float));
        captured=true;
    }

    void commit(int kept) {
        if (!observing) return;
        if (!captured || kept<1 || kept>rows) { abandon(); return; }
        observing=false;
        ids.clear();
        counts.clear();
        for (int key=0; key<MF_PAIRS; ++key) {
            if (!usage[key]) continue;
            ids.push_back(uint16_t(key));
            counts.push_back(usage[key]);
        }
        auto forecast=mf_step(engine.get(),ids.data(),counts.data(),ids.size(),rows,
                              states.data()+(kept-1)*MF_CONTEXT,first);
        if (!forecast) {
            std::fprintf(stderr,"Mac forecast disabled: %s\n",mf_error());
            engine.reset();
            abandon();
            return;
        }
        for (int p=0; p<MF_PAIRS; ++p) scores[p]=reuse(forecast+4*p);
        nextPosition=position+kept;
        ready=true;
        if (++windows==1) std::fprintf(stderr,"Mac forecast: first prediction complete\n");
    }

    const float *priorities() const {
        return apply && observing && ready && !first ? scores.data() : nullptr;
    }
    void noteChange() { ++changed; }
    uint64_t steps() const { return windows; }
    uint64_t changes() const { return changed; }
    void report(FILE *out) const {
        if (engine) std::fprintf(out,"Mac forecast: %s, %llu predictions, %llu changed evictions\n",
                                apply ? "apply" : "shadow",(unsigned long long)windows,(unsigned long long)changed);
    }
};
} // namespace mf
