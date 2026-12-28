#include "Replay.h"
#include <cstdio>
#include <cstring>
#include <charconv>

int main(int argc,char **argv) {
    auto usage=[] {
        std::fprintf(stderr, "Usage: moe-replay MODEL TRACE [auto|metal|accelerate] [512..24576 slots]\n");
        return 2;
    };
    if (argc<3 || argc>5) return usage();
    int backend=MF_AUTO, slots=1927;
    if (argc>=4) {
        if (std::strcmp(argv[3],"metal")==0) backend=MF_METAL;
        else if (std::strcmp(argv[3],"accelerate")==0) backend=MF_ACCELERATE;
        else if (std::strcmp(argv[3],"auto")!=0) return usage();
    }
    if (argc==5) {
        const char *end=argv[4]+std::strlen(argv[4]);
        auto result=std::from_chars(argv[4],end,slots);
        if (result.ec!=std::errc{} || result.ptr!=end || slots<512 || slots>MF_PAIRS) return usage();
    }
    auto r=mf_replay_open(argv[1],argv[2],backend,slots);
    if (!r) { std::fprintf(stderr,"%s\n",mf_error()); return 1; }
    MFSnapshot s{};
    int status;
    do { status=mf_advance(r,32,&s); } while (status==0);
    mf_replay_close(r);
    if (status<0) { std::fprintf(stderr,"%s\n",mf_error()); return 1; }
    std::printf("{\"backend\":\"%s\",\"windows\":%d,\"slots\":%d,\"lookups\":%lld,"
                "\"lru_reads\":%lld,\"forecast_reads\":%lld,\"mean_prediction_ms\":%.5f,\"replay_ms\":%.3f}\n",
                s.backend==MF_METAL ? "metal" : "accelerate", s.windows,s.slots,(long long)s.lookups,
                (long long)s.baseline_reads,(long long)s.forecast_reads,s.prediction_ms/s.windows,s.elapsed_ms);
}
