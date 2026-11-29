#ifndef CHEPP_NNUE_ACCUMULATOR_TPP
#define CHEPP_NNUE_ACCUMULATOR_TPP

#include "accumulator.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

namespace chepp::nnue::layers {

template <IsAccumulator Op>
struct LayerDef<Op> final : Layer<Op> {
    using typename Layer<Op>::Value;

    [[nodiscard]] Result<Usize> load(const std::span<const U8> bytes) noexcept override {
        constexpr Usize weights_bytes = Op::weights_size * sizeof(Value);
        constexpr Usize biases_bytes  = Op::biases_size * sizeof(Value);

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
        return fmt::format("Accumulator[{}x{} -> {}x{}]",
                           Op::input_size,
                           type_name_v<typename Op::Index>,
                           Op::output_size,
                           type_name_v<Value>);
    }

    [[nodiscard]] std::span<const Value> weights() const noexcept override { return m_weights; }
    [[nodiscard]] std::span<const Value> biases() const noexcept override { return m_biases; }

  private:
    std::vector<Value> m_weights{};
    std::vector<Value> m_biases{};
};

template <IsAccumulator Op>
struct BenchmarkDef<Op> {
    using Value = Op::Value;
    using Index = Op::Index;

    [[nodiscard]] static BenchmarkClosure make_closure(const Kernel<Op>& kernel) noexcept {
        std::vector<Index> inputs(std::clamp<Usize>(Op::input_size, 1, 32));
        std::iota(inputs.begin(), inputs.end(), Index{0});
        SimdBuffer<Value> outputs(Op::output_size + kernel.padding());
        const Usize       repetitions = std::max(Usize{128000} / (inputs.size() * Op::output_size), Usize{1});

        return [&kernel, repetitions, inputs = std::move(inputs), outputs = std::move(outputs)](
                   BenchmarkClosureInput) mutable -> BenchmarkClosureOutput {
            volatile BenchmarkClosureOutput out{};
            for (Usize i{0}; i < repetitions; ++i) {
                kernel.forward(inputs.data(), inputs.size(), outputs.data());
                out = out + static_cast<BenchmarkClosureOutput>(outputs[Op::output_size - 1]);
            }
            return out;
        };
    }
};

} // namespace chepp::nnue::layers

#endif // CHEPP_NNUE_ACCUMULATOR_TPP
