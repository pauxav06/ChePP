#include "layer.h"

#include <hwy/base.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "layer.cpp"
#include <hwy/foreach_target.h>

#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace chepp::nnue::HWY_NAMESPACE {
    HwyTarget current_target() { return HWY_TARGET; }
} // namespace chepp::nnue::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

#include <hwy/aligned_allocator.h>
#include <hwy/nanobenchmark.h>
#include <hwy/targets.h>

#include <limits>

namespace chepp::nnue {

HWY_EXPORT(current_target);

HwyTarget dispatch_target() noexcept { return HWY_DYNAMIC_DISPATCH(current_target)(); }

HwyTarget supported_targets() noexcept { return hwy::SupportedTargets(); }

std::string_view target_name(const HwyTarget target) noexcept { return hwy::TargetName(target); }

Usize simd_alignment() noexcept { return HWY_ALIGNMENT; }

} // namespace chepp::nnue

namespace chepp::nnue::layers {

double benchmark_closure(const BenchmarkClosure& closure) noexcept {
    hwy::FuncInput inputs[]{1};
    hwy::Result    results[std::size(inputs)]{};

    hwy::Params params{};
    params.verbose           = false;
    params.target_rel_mad    = 0.1;
    params.precision_divisor = 256;
    params.seconds_per_eval  = 4e-5;

    const auto prev    = hwy::SetWarnFunc([](const char*, int, const char*) {});
    const auto success = hwy::MeasureClosure(
        [&closure](const hwy::FuncInput in) -> hwy::FuncOutput { return closure(in); },
        std::data(inputs),
        std::size(inputs),
        std::data(results),
        params);
    hwy::SetWarnFunc(prev);

    if (success != 0) {
        return static_cast<double>(results->ticks);
    }
    return std::numeric_limits<double>::max();
}

} // namespace chepp::nnue::layers

#endif // HWY_ONCE
