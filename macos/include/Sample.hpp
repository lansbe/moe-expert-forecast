#pragma once
#include "Forecast.h"
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace mf {
class Sample {
    std::ifstream file;
    int index=0;

    static void verify(bool ok, const char *detail) {
        if (!ok) throw std::runtime_error(detail);
    }
    void read(void *p, size_t n) {
        verify(bool(file.read(static_cast<char *>(p), n)), "Sample is missing or truncated.");
    }
    template<typename T> T next() { T x{}; read(&x,sizeof(x)); return x; }

public:
    int total, rows=0;
    bool first=false, hasHidden=false;
    std::vector<uint16_t> ids;
    std::vector<uint8_t> counts;
    std::array<float,MF_CONTEXT> ctx{};

    explicit Sample(const char *path) : file(path,std::ios::binary) {
        char tag[8];
        read(tag,sizeof(tag));
        verify(std::memcmp(tag,"MOETR001",8)==0, "Not a Mac forecast trace.");
        total=next<int32_t>();
        verify(total>0 && total<=10000000, "Invalid window count.");
    }
    void advance() {
        verify(index<total, "No more windows.");
        size_t n=next<uint16_t>();
        rows=next<uint8_t>();
        int flags=next<uint8_t>();
        verify(n>0 && n<=MF_PAIRS && rows>0 && flags<=3, "Invalid window header.");
        first=flags&1;
        hasHidden=flags&2;
        ids.resize(n); counts.resize(n);
        read(ids.data(),2*n);
        read(counts.data(),n);
        for (size_t j=0; j<n; ++j)
            verify(ids[j]<MF_PAIRS && (!j || ids[j]>ids[j-1]) && counts[j]>0 && counts[j]<=rows,
                   "Invalid sample routing.");
        if (hasHidden) {
            _Float16 half[MF_CONTEXT];
            read(half,sizeof(half));
            for (int i=0; i<MF_CONTEXT; ++i) {
                ctx[i]=float(half[i]);
                verify(std::isfinite(ctx[i]),"Invalid sample hidden state.");
            }
        }
        if (++index==total) verify(file.peek()==EOF, "Trailing data in sample.");
    }
};
} // namespace mf
