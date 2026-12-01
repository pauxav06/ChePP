#ifndef CHEPP_NNUE_SQR_RELU_TPP
#define CHEPP_NNUE_SQR_RELU_TPP

#include "sqr_relu.h"

#include <algorithm>

namespace chepp::nnue::layers {

template <IsSqrClippedRelu Op>
struct LayerDef<Op> final : Layer<Op> {
    [[nodiscard]] Result<Usize> load(std::span<const U8>) noexcept override { return Usize{0}; }

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("SqrClippedReLU[{}x{} -> {}, shift={}]",
                           Op::size,
                           type_name_v<typename Op::Input>,
                           type_name_v<typename Op::Output>,
                           Op::shift);
    }
};

template <IsSqrClippedRelu Op>
struct BenchmarkDef<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;

    [[nodiscard]] static BenchmarkClosure make_closure(const Kernel<Op>& kernel, const Samples<Input> samples) noexcept {
        auto in = benchmark_rows(samples, Op::size, kernel.input_padding(), [](auto row) {
            fill_random(row, Input{-10000}, Input{10000});
        });
        return dense_closure(std::move(in),
                             SimdBuffer<Output>(Op::size + kernel.output_padding()),
                             Op::size,
                             [&kernel](const Input* i, Output* o) { kernel.forward(i, o); });
    }
};

} // namespace chepp::nnue::layers

#endif // CHEPP_NNUE_SQR_RELU_TPP
