#pragma once
#include "Forecast.h"
#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mf {
extern thread_local std::string errorText;
using Floats = std::vector<float>;
using Params = std::map<std::string, Floats>;
constexpr int P = MF_PAIRS, D = MF_CONTEXT, H = 64, F = 18, R = MF_RANGES;

// CPU and GPU share the stateful preprocessing and the C ABI. Backends own and
// reuse all large intermediates. Input layout: 9 history, 4 scores, 5 shared.
class Network {
public:
    virtual ~Network() = default;
    virtual const char *name() const = 0;
    virtual float *input() = 0;
    virtual const float *run(const float *film) = 0;
};
std::unique_ptr<Network> makeMetal(const Params& params);
} // namespace mf
