#ifndef CHEPP_NNUE_LAYER_H_
#define CHEPP_NNUE_LAYER_H_

// Each operation `Op` (e.g. Accumulator<...>) is split across four files:
//   X.h      the Op type, `Layer<Op>` (abstract weights holder) and `Kernel<Op>` (abstract kernel interface)
//   X.tpp    `LayerDef<Op>` (concrete weights holder) and `BenchmarkDef<Op>`
//   X-inl.h  `HWY_NAMESPACE::KernelDef<Op, cfg>`, one implementation per config, compiled once per SIMD target
//   X.cpp    foreach_target over X-inl.h, then registers the concrete ops/configs in a KernelRegistry

#include "expected.h"
#include "utils.h"

#include <algorithm>
#include <functional>
#include <random>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace chepp::nnue {
    using HwyTarget = I64;

    [[nodiscard]] HwyTarget dispatch_target() noexcept;
    [[nodiscard]] HwyTarget supported_targets() noexcept;
    [[nodiscard]] std::string_view target_name(HwyTarget target) noexcept;
    [[nodiscard]] Usize simd_alignment() noexcept;
} // namespace chepp::nnue

namespace chepp::nnue::layers {

using namespace chepp::utils;
using namespace chepp::nnue::utils;

template <typename Op>
struct Layer;

template <typename Op>
struct LayerDef;

template <typename Op>
struct Kernel;

template <typename Op>
struct BenchmarkDef;

// Maps (target, Op, cfg) to the concrete kernel type; specialized for each target in layer-inl.h.
// The primary template has no `type`, which means "no kernel for this combination".
template <HwyTarget, typename Op, auto cfg>
struct KernelTargetBinder {};

template <HwyTarget target, typename Op, auto cfg>
concept HasTargetKernel = requires { typename KernelTargetBinder<target, Op, cfg>::type; };

template <HwyTarget target, typename Op, auto cfg>
using TargetKernel = typename KernelTargetBinder<target, Op, cfg>::type;

using BenchmarkClosureInput  = Usize;
using BenchmarkClosureOutput = U64;
using BenchmarkClosure       = std::function<BenchmarkClosureOutput(BenchmarkClosureInput)>;

// Fastest of several interleaved runs per closure, in timer ticks; empty when stopped.
// Uniform sample of at most `capacity` records from a stream (reservoir sampling).
template <typename T>
class SampleSet {
  public:
    explicit SampleSet(const Usize capacity = 256) noexcept : m_capacity(capacity) {}

    void add(const std::span<const T> record) noexcept {
        ++m_seen;
        if (m_records.size() < m_capacity) {
            m_records.emplace_back(record.begin(), record.end());
        } else if (const U64 j = m_rng() % m_seen; j < m_capacity) {
            m_records[j].assign(record.begin(), record.end());
        }
    }

    [[nodiscard]] std::span<const std::vector<T>> records() const noexcept { return m_records; }

  private:
    Usize                       m_capacity;
    U64                         m_seen{0};
    std::mt19937_64             m_rng{1};
    std::vector<std::vector<T>> m_records{};
};

template <typename T>
using Samples = std::span<const std::vector<T>>;

// Number of input values of a dense layer.
template <typename Op>
inline constexpr Usize input_count = [] {
    if constexpr (requires { Op::input_size; }) {
        return Op::input_size;
    } else {
        return Op::size;
    }
}();

// What a benchmark sample of `Op` holds: feature indices for accumulators, input values otherwise.
template <typename Op>
struct SampleType {
    using type = Op::Input;
};

template <typename Op>
    requires requires { typename Op::Index; }
struct SampleType<Op> {
    using type = Op::Index;
};

// Benchmark inputs, one row per sample (or one row filled by `fill` without samples), rows `stride` apart.
template <typename T>
struct BenchmarkRows {
    SimdBuffer<T> data;
    Usize         rows;
    Usize         stride;
};

template <typename T, typename Fill>
[[nodiscard]] BenchmarkRows<T>
benchmark_rows(const Samples<T> samples, const Usize width, const Usize padding, Fill&& fill) noexcept {
    const Usize stride = pad_up(width + padding, std::max(simd_alignment() / sizeof(T), Usize{1}));
    const Usize rows   = std::max(samples.size(), Usize{1});
    BenchmarkRows<T> res{SimdBuffer<T>(rows * stride), rows, stride};
    if (samples.empty()) {
        fill(std::span<T>{res.data.data(), width});
    }
    for (Usize r = 0; r < samples.size(); ++r) {
        std::copy_n(samples[r].begin(), std::min(width, samples[r].size()), res.data.data() + r * stride);
    }
    return res;
}

// Runs `forward(row, out)` over all rows, repeated until about `work` row-units of work per call.
template <typename In, typename Out, typename Forward>
[[nodiscard]] BenchmarkClosure
dense_closure(BenchmarkRows<In> in, SimdBuffer<Out> out, const Usize work_per_row, Forward forward) noexcept {
    const Usize repetitions = std::max(Usize{128000} / (work_per_row * in.rows), Usize{1});
    return [repetitions, in = std::move(in), out = std::move(out), forward](BenchmarkClosureInput) mutable
           -> BenchmarkClosureOutput {
        volatile BenchmarkClosureOutput sum{};
        for (Usize i = 0; i < repetitions; ++i) {
            for (Usize r = 0; r < in.rows; ++r) {
                forward(in.data.data() + r * in.stride, out.data());
                sum = sum + static_cast<BenchmarkClosureOutput>(out[0]);
            }
        }
        return sum;
    };
}

[[nodiscard]] std::vector<double> time_closures(std::span<const BenchmarkClosure> closures,
                                                const std::stop_token&             stop_token) noexcept;

struct ScalarConfig {
    constexpr bool operator==(const ScalarConfig&) const noexcept = default;
};
inline constexpr ScalarConfig scalar_config{};

} // namespace chepp::nnue::layers

template <>
struct std::hash<chepp::nnue::layers::ScalarConfig> {
    std::size_t operator()(const chepp::nnue::layers::ScalarConfig&) const noexcept { return 0; }
};

#endif // CHEPP_NNUE_LAYER_H_
