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

    [[nodiscard]] static BenchmarkClosure make_closure(const Kernel<Op>& kernel, const Samples<Input> samples) noexcept {
        auto in = benchmark_rows(samples, Op::input_size, 0, [](auto row) { fill_random(row, Input{-200}, Input{400}); });
        return dense_closure(std::move(in),
                             SimdBuffer<Output>(Op::output_size + kernel.output_padding()),
                             Op::input_size,
                             [&kernel](const Input* i, Output* o) { kernel.forward(i, o); });
    }
};

} // namespace chepp::nnue::layers

#endif // CHEPP_NNUE_PAIRWISE_TPP
