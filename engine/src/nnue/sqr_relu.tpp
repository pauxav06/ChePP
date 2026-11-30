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

    [[nodiscard]] static BenchmarkClosure make_closure(const Kernel<Op>& kernel) noexcept {
        SimdBuffer<Input> inputs(Op::size + kernel.input_padding());
        fill_random(inputs, Input{-10000}, Input{10000});
        SimdBuffer<Output> outputs(Op::size + kernel.output_padding());
        const Usize        repetitions = std::max(Usize{128000} / Op::size, Usize{1});

        return [&kernel, repetitions, inputs = std::move(inputs), outputs = std::move(outputs)](
                   BenchmarkClosureInput) mutable -> BenchmarkClosureOutput {
            volatile BenchmarkClosureOutput out{};
            for (Usize i{0}; i < repetitions; ++i) {
                kernel.forward(inputs.data(), outputs.data());
                out = out + static_cast<BenchmarkClosureOutput>(outputs[Op::size - 1]);
            }
            return out;
        };
    }
};

} // namespace chepp::nnue::layers

#endif // CHEPP_NNUE_SQR_RELU_TPP
