#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "Network.hpp"
#include <stdexcept>

namespace mf {
namespace {
// Compile at runtime so Command Line Tools are enough. Each thread processes
// four channels, and the entire MLP stays in a single command buffer.
const char *source = R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void film(device float4 *x [[buffer(0)]], constant float4 *bias [[buffer(1)]],
                 constant float4 *gate [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint j = i % 16;
    x[i] = max(0.f, (x[i]+bias[j])*(1.f+gate[j])+gate[16+j]);
}
kernel void relu_bias(device float4 *x [[buffer(0)]], constant float4 *bias [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    x[i] = max(0.f, x[i]+bias[i%16]);
}
kernel void output_counts(device float4 *y [[buffer(0)]], constant float4 *bias [[buffer(1)]],
                          device const float *x [[buffer(2)]], device const float4 *prior [[buffer(3)]],
                          uint p [[thread_position_in_grid]]) {
    uint k = p*18+9;
    float4 scores(x[k], x[k+1], x[k+2], x[k+3]);
    float4 logits = y[p]+bias[0]+scores+prior[p];
    y[p] = float4(1,3,12,48)/(1.f+exp(-logits));
}
)msl";

void check(bool ok, const char *where, NSError *err=nil) {
    if (!ok) throw std::runtime_error(std::string(where) + (err ? ": " + std::string(err.localizedDescription.UTF8String) : ""));
}

class MetalNet final : public Network {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    MPSMatrix *acts[4], *weights[3];
    MPSMatrixMultiplication *gemm[3];
    id<MTLComputePipelineState> activation[3];
    id<MTLBuffer> bias[3], prior;
    std::string label;
    id<MTLBuffer> buffer(size_t count, const float *data=nullptr) {
        auto b = [device newBufferWithLength:count*sizeof(float) options:MTLResourceStorageModeShared];
        check(b!=nil, "Metal buffer allocation failed");
        if (data) std::memcpy(b.contents, data, count*sizeof(float));
        return b;
    }
    MPSMatrix *matrix(int rows, int cols, const float *values=nullptr) {
        auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
                                      rowBytes:cols*sizeof(float) dataType:MPSDataTypeFloat32];
        auto data = buffer(rows*cols, values);
        auto m = [[MPSMatrix alloc] initWithBuffer:data descriptor:desc];
        check(m!=nil, "Metal matrix allocation failed");
        return m;
    }
public:
    explicit MetalNet(const Params& w) {
        device = MTLCreateSystemDefaultDevice();
        check(device!=nil && MPSSupportsMTLDevice(device), "Metal Performance Shaders unavailable");
        label = "Metal · " + std::string(device.name.UTF8String);
        queue = [device newCommandQueue];
        check(queue!=nil, "No Metal command queue");
        NSError *err = nil;
        auto options = [[MTLCompileOptions alloc] init];
        options.mathMode = MTLMathModeSafe;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&err];
        check(lib!=nil, "Metal shader compilation failed", err);
        NSString *kernels[] = {@"film", @"relu_bias", @"output_counts"};
        constexpr int widths[] = {F,H,H,R};
        acts[0] = matrix(P,F);
        for (int i=0; i<3; ++i) {
            auto function = [lib newFunctionWithName:kernels[i]];
            check(function!=nil, "Missing Metal shader");
            activation[i] = [device newComputePipelineStateWithFunction:function error:&err];
            check(activation[i]!=nil, "Metal pipeline creation failed", err);
            const int in = widths[i], out = widths[i+1];
            std::string prefix = "mlp." + std::to_string(2*i);
            acts[i+1] = matrix(P,out);
            weights[i] = matrix(out,in,w.at(prefix+".weight").data());
            bias[i] = buffer(out,w.at(prefix+".bias").data());
            gemm[i] = [[MPSMatrixMultiplication alloc] initWithDevice:device transposeLeft:NO
                        transposeRight:YES resultRows:P resultColumns:out interiorColumns:in alpha:1 beta:0];
            check(gemm[i]!=nil, "Metal matrix kernel unavailable");
        }
        prior = buffer(P*R,w.at("b").data());
    }
    const char *name() const override { return label.c_str(); }
    float *input() override { return static_cast<float *>(acts[0].data.contents); }
    const float *run(const float *gate) override {
        @autoreleasepool {
            auto commands = [queue commandBuffer];
            check(commands!=nil, "Metal command buffer unavailable");
            for (int i=0; i<3; ++i) {
                [gemm[i] encodeToCommandBuffer:commands leftMatrix:acts[i]
                      rightMatrix:weights[i] resultMatrix:acts[i+1]];
                auto enc = [commands computeCommandEncoder];
                check(enc!=nil, "No Metal command encoder");
                [enc setComputePipelineState:activation[i]];
                [enc setBuffer:acts[i+1].data offset:0 atIndex:0];
                [enc setBuffer:bias[i] offset:0 atIndex:1];
                if (i==0) [enc setBytes:gate length:2*H*sizeof(float) atIndex:2];
                if (i==2) {
                    [enc setBuffer:acts[0].data offset:0 atIndex:2];
                    [enc setBuffer:prior offset:0 atIndex:3];
                }
                const NSUInteger count = i==2 ? P : P*H/4;
                [enc dispatchThreads:MTLSizeMake(count,1,1)
                      threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc endEncoding];
            }
            [commands commit];
            [commands waitUntilCompleted];
            check(commands.status==MTLCommandBufferStatusCompleted, "Metal evaluation failed", commands.error);
            return static_cast<const float *>(acts[3].data.contents);
        }
    }
};
} // namespace

std::unique_ptr<Network> makeMetal(const Params& w) {
    @autoreleasepool { return std::make_unique<MetalNet>(w); }
}
} // namespace mf
