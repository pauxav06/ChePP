#ifndef CHEPP_NNUE_LAYER_H_
#define CHEPP_NNUE_LAYER_H_

// Each operation `Op` (e.g. Accumulator<...>) is split across four files:
//   X.h      the Op type, `Layer<Op>` (abstract weights holder) and `Kernel<Op>` (abstract kernel interface)
//   X.tpp    `LayerDef<Op>` (concrete weights holder) and `BenchmarkDef<Op>`
//   X-inl.h  `HWY_NAMESPACE::KernelDef<Op, cfg>`, one implementation per config, compiled once per SIMD target
//   X.cpp    foreach_target over X-inl.h, then registers the concrete ops/configs in a KernelRegistry

#include "expected.h"
#include "utils.h"

#include <functional>
#include <string>
#include <string_view>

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

[[nodiscard]] double benchmark_closure(const BenchmarkClosure& closure) noexcept;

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
