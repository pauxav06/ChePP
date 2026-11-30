#ifndef CHEPP_NNUE_PAIRWISE_TPP
#define CHEPP_NNUE_PAIRWISE_TPP

#include "pairwise.h"

#include <algorithm>

namespace chepp::nnue::layers {

template <IsPairwiseMul Op>
struct LayerDef<Op> final : Layer<Op> {
    [[nodiscard]] Result<Usize> load(std::span<const U8>) noexcept override { return Usize{0}; }

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("PairwiseMul[{}x{} -> {}x{}, clip={}, shift={}]",
                           Op::input_size,
                           type_name_v<typename Op::Input>,
                           Op::output_size,
                           type_name_v<typename Op::Output>,
                           Op::clip,
                           Op::shift);
    }
};

template <IsPairwiseMul Op>
struct BenchmarkDef<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;

    [[nodiscard]] static BenchmarkClosure make_closure(const Kernel<Op>& kernel) noexcept {
        SimdBuffer<Input> inputs(Op::input_size);
        fill_random(inputs, Input{-200}, Input{400});
        SimdBuffer<Output> outputs(Op::output_size + kernel.output_padding());
        const Usize        repetitions = std::max(Usize{128000} / Op::input_size, Usize{1});

        return [&kernel, repetitions, inputs = std::move(inputs), outputs = std::move(outputs)](
                   BenchmarkClosureInput) mutable -> BenchmarkClosureOutput {
            volatile BenchmarkClosureOutput out{};
            for (Usize i{0}; i < repetitions; ++i) {
                kernel.forward(inputs.data(), outputs.data());
                out = out + static_cast<BenchmarkClosureOutput>(outputs[Op::output_size - 1]);
            }
            return out;
        };
    }
};

} // namespace chepp::nnue::layers

#endif // CHEPP_NNUE_PAIRWISE_TPP
