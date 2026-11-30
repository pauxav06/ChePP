#ifndef CHEPP_NNUE_AFFINE_TPP
#define CHEPP_NNUE_AFFINE_TPP

#include "affine.h"

#include <random>

#include <algorithm>
#include <cstring>
#include <vector>

namespace chepp::nnue::layers {

template <IsAffine Op>
struct LayerDef<Op> final : Layer<Op> {
    using typename Layer<Op>::Weight;
    using typename Layer<Op>::Bias;

    [[nodiscard]] Result<Usize> load(const std::span<const U8> bytes) noexcept override {
        constexpr Usize weights_bytes = Op::weights_size * sizeof(Weight);
        constexpr Usize biases_bytes  = Op::biases_size * sizeof(Bias);

        if (bytes.size() < weights_bytes + biases_bytes) {
            return fail(Errc::TruncatedNetwork,
                        fmt::format("{}: expected {} bytes, got {}", name(), weights_bytes + biases_bytes, bytes.size()));
        }

        m_weights.resize(Op::weights_size);
        std::memcpy(m_weights.data(), bytes.data(), weights_bytes);

        m_biases.resize(Op::biases_size);
        std::memcpy(m_biases.data(), bytes.data() + weights_bytes, biases_bytes);

        return weights_bytes + biases_bytes;
    }

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("Affine[{}x{} -> {}x{}, weights={}, biases={}]",
                           Op::input_size,
                           type_name_v<typename Op::Input>,
                           Op::output_size,
                           type_name_v<typename Op::Output>,
                           type_name_v<Weight>,
                           type_name_v<Bias>);
    }

    [[nodiscard]] std::span<const Weight> weights() const noexcept override { return m_weights; }
    [[nodiscard]] std::span<const Bias>   biases() const noexcept override { return m_biases; }

  private:
    std::vector<Weight> m_weights{};
    std::vector<Bias>   m_biases{};
};

template <IsAffine Op>
struct BenchmarkDef<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;

    [[nodiscard]] static BenchmarkClosure make_closure(const Kernel<Op>& kernel) noexcept {
        SimdBuffer<Input> inputs(Op::input_size + kernel.input_padding());
        fill_random(inputs, Input{0});
        if constexpr (std::is_same_v<Input, U8>) {
            // inputs come from clipped activations: about half of the 4-byte chunks are zero
            std::mt19937 rng{1234};
            for (Usize c = 0; c * 4 < inputs.size(); ++c) {
                if (rng() % 2 == 0) std::fill_n(inputs.data() + c * 4, std::min<Usize>(4, inputs.size() - c * 4), U8{0});
            }
        }
        SimdBuffer<Output> outputs(Op::output_size + kernel.output_padding());
        const Usize        repetitions = std::max(Usize{128000} / (Op::input_size * Op::output_size), Usize{1});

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

#endif // CHEPP_NNUE_AFFINE_TPP
