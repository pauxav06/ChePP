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

    // A sample is one incremental update: [n_added, added..., removed...].
    [[nodiscard]] static BenchmarkClosure make_closure(const Kernel<Op>& kernel, const Samples<Index> samples) noexcept {
        std::vector<std::vector<Index>> updates(samples.begin(), samples.end());
        if (updates.empty()) {
            updates.push_back({Index{2}, Index{0}, Index{1}, Index{2}});
        }
        Usize features = 0;
        for (const auto& u : updates) {
            features += u.size() - 1;
        }
        SimdBuffer<Value> in(Op::output_size + kernel.padding());
        SimdBuffer<Value> out(Op::output_size + kernel.padding());
        const Usize       repetitions = std::max(Usize{128000} / (std::max(features, Usize{1}) * Op::output_size), Usize{1});

        return [&kernel, repetitions, updates = std::move(updates), in = std::move(in), out = std::move(out)](
                   BenchmarkClosureInput) mutable -> BenchmarkClosureOutput {
            volatile BenchmarkClosureOutput sum{};
            for (Usize i{0}; i < repetitions; ++i) {
                for (const auto& u : updates) {
                    const Usize n_added = u[0];
                    kernel.forward_incremental(
                        in.data(), u.data() + 1, n_added, u.data() + 1 + n_added, u.size() - 1 - n_added, out.data());
                    sum = sum + static_cast<BenchmarkClosureOutput>(out[Op::output_size - 1]);
                }
            }
            return sum;
        };
    }
};

} // namespace chepp::nnue::layers

#endif // CHEPP_NNUE_ACCUMULATOR_TPP
