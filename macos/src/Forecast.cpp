#include "Network.hpp"
#include <Accelerate/Accelerate.h>
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

using namespace mf;
thread_local std::string mf::errorText;
namespace {

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

// SECCF2 is data only. Validate the exact released architecture before allocating.
// Do not infer array sizes, element types or operations from the supplied bytes.
struct Reader {
    std::ifstream file;
    explicit Reader(const char *path) : file(path, std::ios::binary) {
        require(file.good(), "Cannot open the SECCF2 model.");
    }
    void read(void *out, size_t n) {
        require(bool(file.read(static_cast<char *>(out), n)), "Incomplete SECCF2 model.");
    }
    template<class T> T next() { T x{}; read(&x, sizeof(x)); return x; }
};

Params readModel(const char *path, float& low, float& high) {
    Reader reader(path);
    char tag[8];
    reader.read(tag, 8);
    require(std::memcmp(tag, "SECCF2\0", 8) == 0 && reader.next<uint32_t>() == 2 &&
            reader.next<uint32_t>() == 1, "Need SECCF2 v2, feature contract 1.");
    uint8_t feature[32];
    reader.read(feature, sizeof(feature)); // Informational in the original contract.
    for (int n : {48,512,D,H,9,R,F,3,0,1,1,1,13})
        require(reader.next<int32_t>() == n, "Unsupported architecture. Use the bundled Qwen3.8 forecaster.");
    low = reader.next<float>();
    high = reader.next<float>();
    require(low > 0 && high >= low && std::isfinite(high), "Invalid decay bounds.");
    for (int i=0; i<3; ++i) require(std::isfinite(reader.next<float>()), "Invalid controller value.");
    require(reader.next<uint32_t>() == 1 && reader.next<uint32_t>() == 16, "Expected FiLM and 16 tensors.");
    std::map<std::string, std::vector<int>> shapes = {
        {"E",{P,H}}, {"b",{P,R}}, {"U",{R,D,H}}, {"theta",{48,5}}, {"rank_log",{P}}, {"topic_hls",{3}},
        {"mlp.0.weight",{H,F}}, {"mlp.0.bias",{H}}, {"mlp.2.weight",{H,H}}, {"mlp.2.bias",{H}},
        {"mlp.4.weight",{R,H}}, {"mlp.4.bias",{R}}, {"film_c1.weight",{H,D}}, {"film_c1.bias",{H}},
        {"film_c2.weight",{H*2,H}}, {"film_c2.bias",{H*2}}
    };
    Params out;
    for (int i=0; i<16; ++i) {
        const auto length = reader.next<uint16_t>();
        require(length > 0 && length < 64, "Invalid tensor name.");
        std::string key(length, '\0');
        reader.read(key.data(), length);
        auto it = shapes.find(key);
        require(it != shapes.end(), "Unknown or duplicate tensor.");
        require(reader.next<uint8_t>() == 0 && reader.next<uint8_t>() == it->second.size(), "Bad tensor type or rank.");
        size_t size = 1;
        for (int dim : it->second) {
            require(reader.next<int32_t>() == dim, "Bad tensor shape.");
            size *= dim;
        }
        require(reader.next<uint64_t>() == size * sizeof(float), "Bad tensor length.");
        auto& values = out[key];
        values.resize(size);
        uint8_t expected[32], actual[32];
        reader.read(expected, 32);
        reader.read(values.data(), size * sizeof(float));
        CC_SHA256(values.data(), CC_LONG(size * sizeof(float)), actual);
        require(std::memcmp(expected, actual, 32) == 0, "Damaged tensor. SHA-256 mismatch.");
        for (float value : values) require(std::isfinite(value), "Non-finite model weight.");
        shapes.erase(it);
    }
    for (float x : out.at("topic_hls")) require(x > 0, "Invalid topic half-life.");
    require(reader.file.peek() == EOF, "Unexpected data after the last tensor.");
    return out;
}

class AccelerateNet final : public Network {
    const Params& w;
    Floats x = Floats(P*F), a = Floats(P*H), b = Floats(P*H), y = Floats(P*R);
    void linear(const float *in, int width, const char *matrix, float *out, int columns) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, P, columns, width,
                    1, in, width, w.at(matrix).data(), width, 0, out, columns);
    }
public:
    explicit AccelerateNet(const Params& weights) : w(weights) {}
    const char *name() const override { return "Accelerate"; }
    float *input() override { return x.data(); }
    const float *run(const float *film) override {
        linear(x.data(), F, "mlp.0.weight", a.data(), H);
        const auto& b0 = w.at("mlp.0.bias");
        for (int i=0; i<P*H; ++i) {
            int j = i % H;
            a[i] = std::max(0.f, (a[i]+b0[j])*(1.f+film[j])+film[H+j]);
        }
        linear(a.data(), H, "mlp.2.weight", b.data(), H);
        const auto& b2 = w.at("mlp.2.bias");
        for (int i=0; i<P*H; ++i) b[i] = std::max(0.f, b[i]+b2[i%H]);
        linear(b.data(), H, "mlp.4.weight", y.data(), R);
        const auto& b4 = w.at("mlp.4.bias");
        const auto& bias = w.at("b");
        constexpr float ranges[] = {1,3,12,48};
        for (int i=0; i<P*R; ++i) {
            const float logit = y[i]+b4[i%R]+x[i/R*F+9+i%R]+bias[i];
            y[i] = ranges[i%R] / (1.f+std::exp(-logit));
        }
        return y.data();
    }
};
} // namespace

struct MFForecaster {
    Params w;
    std::unique_ptr<Network> net;
    Floats moving = Floats(5*P), centers = Floats(3*D), scores = Floats(P*R);
    std::vector<int> age = std::vector<int>(P, -1);
    float step[48][5], contextStep[3], logAge[4097];
    int requestAge = -1;

    MFForecaster(const char *model, int backend) {
        float lo, hi;
        w = readModel(model, lo, hi);
        if (backend != MF_ACCELERATE) {
            try { net = makeMetal(w); }
            catch (const std::exception&) { if (backend == MF_METAL) throw; }
        }
        if (!net) net = std::make_unique<AccelerateNet>(w);
        auto rate = [](double h) { return float(1.0 - std::exp2(-1.0/h)); };
        for (int l=0; l<48; ++l) for (int j=0; j<5; ++j)
            step[l][j] = rate(std::clamp(std::exp(w.at("theta")[l*5+j]), lo, hi));
        for (int j=0; j<3; ++j) contextStep[j] = rate(w.at("topic_hls")[j]);
        for (int i=0; i<=4096; ++i) logAge[i] = std::log1p(double(i));
    }

    const float *predict(const uint16_t *ids, const uint8_t *counts, size_t used, int rows,
                         const float *hidden, bool first) {
        require(rows >= 1 && rows <= 255 && used <= P && (!used || (ids && counts)), "Bad window sizes.");
        for (size_t i=0; i<used; ++i)
            require(ids[i]<P && (!i || ids[i] > ids[i-1]) && counts[i]>0 && counts[i]<=rows,
                    "Invalid expert ids or counts.");
        float ctx[D] = {}, shared[5] = {};
        if (hidden) {
            double sum = 0, sq = 0;
            for (int j=0; j<D; ++j) {
                require(std::isfinite(hidden[j]) && std::abs(hidden[j])<=65504, "Invalid hidden state.");
                ctx[j] = float((_Float16)hidden[j]); // Training traces were rounded to fp16.
                sum += ctx[j];
                sq += double(ctx[j])*ctx[j];
            }
            const double mean = sum/D, sd = std::sqrt(std::max(1e-12, sq/D-mean*mean));
            for (float& v : ctx) v = float((v-mean)/sd);
            float norm = cblas_snrm2(D,ctx,1);
            for (int t=0; t<3; ++t) {
                float *avg = centers.data()+t*D;
                float denom = norm*cblas_snrm2(D,avg,1);
                if (denom>1e-12f) shared[t] = 1.f-cblas_sdot(D,avg,1,ctx,1)/denom;
                for (int d=0; d<D; ++d) avg[d] += contextStep[t]*(ctx[d]-avg[d]);
            }
        }
        requestAge = first ? 0 : std::min(requestAge+1, 65536);
        shared[3] = first;
        shared[4] = std::log1p(float(requestAge));

        float directions[R*H], mid[H], film[2*H];
        const float *u = w.at("U").data();
        for (int j=0; j<R; ++j)
            cblas_sgemv(CblasRowMajor,CblasTrans,D,H,1,u+j*D*H,H,ctx,1,0,directions+j*H,1);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,P,R,H,1,w.at("E").data(),H,directions,H,0,scores.data(),R);
        std::memcpy(mid, w.at("film_c1.bias").data(), sizeof(mid));
        cblas_sgemv(CblasRowMajor,CblasNoTrans,H,D,1,w.at("film_c1.weight").data(),D,ctx,1,1,mid,1);
        for (float& v : mid) v = std::max(v, 0.f);
        std::memcpy(film, w.at("film_c2.bias").data(), sizeof(film));
        cblas_sgemv(CblasRowMajor,CblasNoTrans,2*H,H,1,w.at("film_c2.weight").data(),H,mid,1,1,film,1);

        float *x = net->input();
        const auto& rank = w.at("rank_log");
        size_t cursor = 0;
        for (int p=0; p<P; ++p) {
            const bool seen = cursor<used && ids[cursor]==p;
            float *row = x+p*F;
            auto *a = step[p/512];
            for (int j=0; j<5; ++j) {
                float& avg = moving[p*5+j];
                avg -= avg*a[j];
                if (seen) avg += a[j];
                row[j] = avg;
            }
            if (seen) age[p] = 0;
            else if (age[p]>=0) age[p] = std::min(age[p]+1, 4096);
            row[5] = logAge[age[p]<0 ? 4096 : age[p]];
            row[6] = age[p]<0;
            row[7] = seen ? float(counts[cursor++])/rows : 0.f;
            row[8] = rank[p];
            std::memcpy(row+9, scores.data()+p*R, R*sizeof(float));
            std::memcpy(row+13, shared, sizeof(shared));
        }
        return net->run(film);
    }
};

extern "C" const char *mf_error() { return errorText.c_str(); }
extern "C" MFForecaster *mf_open(const char *model, int backend) {
    try {
        errorText.clear();
        require(model && backend>=MF_AUTO && backend<=MF_ACCELERATE, "Invalid model or backend.");
        return new MFForecaster(model, backend);
    } catch (const std::exception& e) { errorText = e.what(); return nullptr; }
}
extern "C" void mf_close(MFForecaster *s) { delete s; }
extern "C" const char *mf_backend(const MFForecaster *s) { return s ? s->net->name() : ""; }
extern "C" const float *mf_ranking(const MFForecaster *s) { return s ? s->w.at("rank_log").data() : nullptr; }
extern "C" const float *mf_step(MFForecaster *s, const uint16_t *ids, const uint8_t *counts,
                                 size_t n, int rows, const float *hidden, int first) {
    try {
        errorText.clear();
        require(s, "Missing session.");
        const float *out = s->predict(ids, counts, n, rows, hidden, first);
        for (int i=0; i<P*R; ++i) require(std::isfinite(out[i]), "Non-finite prediction.");
        return out;
    } catch (const std::exception& e) { errorText = e.what(); return nullptr; }
}
