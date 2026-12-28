// Integration test with the actual Strata SSD worker threads and Metal arena.
// Deterministic miniature expert slices, no language model or server required.
#include "engine/stream.h"
#include "Replay.h"
#include "Sample.hpp"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unistd.h>

namespace {
constexpr int L=48, E=512, K=10;
void expect(bool ok,const char *message) {
    if (!ok) throw std::runtime_error(message);
}
struct Fixture {
    gguf::File data;
    Fixture() {
        char pattern[]="forecast-slices-XXXXXX";
        int fd=mkstemp(pattern);
        expect(fd>=0,"temporary file failed");
        data.path=pattern;
        FILE *file=fdopen(fd,"wb");
        expect(file,"temporary stream failed");
        // The reader gets a file map constructed in memory. All three slices
        // carry their own (layer, expert, slice) marker for byte verification.
        for (int l=0;l<L;++l) {
            int part=0;
            for (std::string type:{"gate","up","down"}) {
                auto name="blk."+std::to_string(l)+".ffn_"+type+"_exps.weight";
                data.tensors[name]={name,{1,1,E},0,uint64_t(ftell(file)),E*4};
                for (int e=0;e<E;++e) {
                    int32_t marker=(l*E+e)*3+part+1;
                    expect(fwrite(&marker,4,1,file)==1,"fixture write failed");
                }
                ++part;
            }
        }
        expect(fclose(file)==0,"fixture flush failed");
    }
    ~Fixture() { std::remove(data.path.c_str()); }
};

uint64_t test(mtl::Context& context, const Fixture& file, const char *mode,
              const char *trace=nullptr, const char *profile=nullptr, bool prefetch=false,
              const std::vector<uint64_t> *expected=nullptr) {
    setenv("STRATA_MAC_FORECAST_MODE",mode,1);
    setenv("STRATA_METAL_PREFETCH",prefetch ? "6" : "0",1);
    strata::metal_engine::ExpertStream stream;
    std::string error;
    if (!stream.open(file.data,error)) throw std::runtime_error(error);
    stream.forecast.configure("unsloth-ud-q6_k_xl-metal.gguf",L,E,MF_CONTEXT,K);
    std::unique_ptr<mf::Sample> sample;
    if (trace) sample=std::make_unique<mf::Sample>(trace);
    const int windows=sample ? sample->total : 12;
    const int slots=sample ? 1927 : 768;
    if (!stream.make_arena(context,slots*16384ull,profile ? profile : "missing-test-profile.bin",64,error))
        throw std::runtime_error(error);
    stream.set_fence_lag(sample ? 0 : 1);
    int64_t pos=21;
    uint64_t checked=0;
    std::array<float,MF_CONTEXT*8> hidden;
    for (size_t i=0;i<hidden.size();++i) hidden[i]=float(int(i%31)-15)/31;
    for (int t=0;t<windows;++t) {
        int rows=1+t%(prefetch ? 8 : 2);
        bool first=t==0 || t==8;
        size_t at=0;
        if (sample) {
            sample->advance();
            rows=sample->rows;
            expect(rows<=8 && sample->hasHidden,"expected one of the bundled decode windows");
            first=sample->first;
            std::copy(sample->ctx.begin(),sample->ctx.end(),hidden.begin());
        }
        if (first) pos+=128; // new request
        stream.forecast.begin(pos,rows,true);
        if (first) expect(!stream.forecast.priorities(),"stale forecast on new request");
        for (int l=0;l<L;++l) {
            int32_t ids[8*K];
            if (sample) {
                // The trace stores frequencies, not token order. Both cache
                // implementations visit distinct ids in ascending order.
                int i=0;
                while (at<sample->ids.size() && sample->ids[at]/E==l) {
                    for (int j=0;j<sample->counts[at];++j) {
                        expect(i<rows*K,"too many ids in layer");
                        ids[i++]=sample->ids[at]%E;
                    }
                    ++at;
                }
                expect(i==rows*K,"wrong number of routed experts");
            } else for (int j=0;j<rows*K;++j) ids[j]=(l*17+t*7+j*13)%E;
            std::array<float,E*8> next;
            if (prefetch) {
                std::fill_n(next.data(),E*rows,-10.f);
                for (int r=0;r<rows;++r) {
                    int e=((l+1)*17+t*7+r*K*13)%E;
                    next[r*E+e]=3.f;
                    next[r*E+(e+81)%E]=2.f; // an unused read-ahead can be cancelled
                }
            }
            const float *predictions=prefetch ? next.data() : nullptr;
            if (t%2) {
                stream.begin_layer(l,rows,K,ids,predictions);
                stream.finish_layer();
            } else stream.at_layer(l,rows,K,ids,predictions);
            for (int j=0;j<rows*K;++j) {
                int key=l*E+ids[j];
                auto code=stream.smap().as<uint32_t>()[key];
                expect(code!=~0u,"requested expert is not mapped");
                auto& chunk=stream.chunk(int(code>>26));
                size_t offset=(code&0x3ffffffu)*size_t(16384);
                expect(offset+12<=chunk.bytes,"expert outside its arena");
                auto data=chunk.as<uint32_t>()+offset/4;
                for (int part=0;part<3;++part) {
                    expect(data[part]==uint32_t(key*3+part+1),"wrong expert slice");
                    ++checked;
                }
            }
        }
        stream.forecast.capture(hidden.data(),rows);
        int keep=!sample && t%4==3 ? 2 : 1;
        stream.forecast.commit(keep);
        pos+=keep;
        if (expected && expected->at(t)!=stream.misses()) {
            throw std::runtime_error(std::string(mode)+" disagrees with app at window "+std::to_string(t+1));
        }
    }
    bool apply=std::string(mode)=="apply";
    expect(stream.forecast.steps()==(std::string(mode)=="off" ? 0:uint64_t(windows)),"missing forecasts");
    expect((stream.forecast.changes()>0)==apply,"unexpected eviction change");
    if (prefetch) expect(stream.prefetch_issued()>0,"prefetch not exercised");
    stream.forecast.begin(pos,2,false);
    expect(!stream.forecast.priorities(),"prefill must use normal cache policy");
    std::printf("%s%s: %llu slices checked, %llu misses, %llu changed evictions\n",
                mode,prefetch ? " + read-ahead" : "",(unsigned long long)checked,
                (unsigned long long)stream.misses(),(unsigned long long)stream.forecast.changes());
    return stream.misses();
}
} // namespace

int main(int argc,char **argv) {
    if (argc!=2 && argc!=4) return 2;
    try {
        setenv("STRATA_MAC_FORECAST",argv[1],1);
        setenv("STRATA_METAL_STREAM_FAKE","0",1);
        setenv("STRATA_METAL_PREFETCH_MAX","3",1);
        setenv("STRATA_METAL_PREFETCH_MRU","0",1);
        setenv("STRATA_METAL_PREFETCH2","0",1);
        setenv("STRATA_METAL_HELD","0",1);
        setenv("STRATA_METAL_ARENA_ELASTIC","0",1);
        setenv("STRATA_METAL_READ_SPLIT","1",1);
        mtl::Context context;
        Fixture fixture;
        if (argc==4) {
            // Replay with the exact same C API as the app, then independently
            // exercise Strata's I/O and cache code. Check every cumulative count.
            std::vector<uint64_t> classic, predictive;
            std::unique_ptr<MFReplay,decltype(&mf_replay_close)> reference(
                mf_replay_open(argv[1],argv[2],MF_AUTO,1927), mf_replay_close);
            if (!reference) throw std::runtime_error(mf_error());
            for (;;) {
                MFSnapshot s{};
                int result=mf_advance(reference.get(),1,&s);
                if (result<0) throw std::runtime_error(mf_error());
                classic.push_back(s.baseline_reads);
                predictive.push_back(s.forecast_reads);
                if (result==1) break;
            }
            reference.reset();
            auto lru=test(context,fixture,"off",argv[2],argv[3],false,&classic);
            auto learned=test(context,fixture,"apply",argv[2],argv[3],false,&predictive);
            expect(lru==670696,"unexpected reference miss count for sample");
            expect(learned>561000 && learned<565000,"unexpected learned miss count for sample");
            std::printf("Matched both app counters at all %zu windows.\n",classic.size());
            return 0;
        }
        auto baseline=test(context,fixture,"off");
        expect(test(context,fixture,"shadow")==baseline,"shadow differs from LRU");
        test(context,fixture,"apply");
        test(context,fixture,"apply",nullptr,nullptr,true);
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"FAIL: %s\n",e.what());
        return 1;
    }
}
