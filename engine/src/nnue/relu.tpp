#ifndef CHEPP_NNUE_RELU_TPP
#define CHEPP_NNUE_RELU_TPP

#include "relu.h"

#include <algorithm>

namespace chepp::nnue::layers {

template <IsClippedRelu Op>
struct LayerDef<Op> final : Layer<Op> {
    [[nodiscard]] Result<Usize> load(std::span<const U8>) noexcept override { return Usize{0}; }

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("ClippedReLU[{}x{} -> {}, Q={}]",
                           Op::size,
                           type_name_v<typename Op::Input>,
                           type_name_v<typename Op::Output>,
                           Op::quantize);
    }
};

template <IsClippedRelu Op>
struct BenchmarkDef<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;

    [[nodiscard]] static BenchmarkClosure make_closure(const Kernel<Op>& kernel, const Samples<Input> samples) noexcept {
        auto in = benchmark_rows(samples, Op::size, kernel.input_padding(), [](auto row) {
            fill_random(row, Input{-1000}, Input{1000});
        });
        return dense_closure(std::move(in),
                             SimdBuffer<Output>(Op::size + kernel.output_padding()),
                             Op::size,
                             [&kernel](const Input* i, Output* o) { kernel.forward(i, o); });
    }
};

} // namespace chepp::nnue::layers

#endif // CHEPP_NNUE_RELU_TPP
