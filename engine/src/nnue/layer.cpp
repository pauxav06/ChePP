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
#include <hwy/timer.h>
#include <hwy/targets.h>

#include <algorithm>
#include <limits>

namespace chepp::nnue {

HWY_EXPORT(current_target);

HwyTarget dispatch_target() noexcept { return HWY_DYNAMIC_DISPATCH(current_target)(); }

HwyTarget supported_targets() noexcept { return hwy::SupportedTargets(); }

std::string_view target_name(const HwyTarget target) noexcept { return hwy::TargetName(target); }

Usize simd_alignment() noexcept { return HWY_ALIGNMENT; }

} // namespace chepp::nnue

namespace chepp::nnue::layers {

std::vector<double> time_closures(const std::span<const BenchmarkClosure> closures,
                                  const std::stop_token&                   stop_token) noexcept {
    constexpr int       rounds = 21;
    std::vector<double> best(closures.size(), std::numeric_limits<double>::max());
    for (const auto& closure : closures) {
        static_cast<void>(closure(0));
    }
    for (int r = 0; r < rounds; ++r) {
        for (Usize i = 0; i < closures.size(); ++i) {
            if (stop_token.stop_requested()) {
                return {};
            }
            const auto start = hwy::timer::Start();
            static_cast<void>(closures[i](0));
            const auto stop = hwy::timer::Stop();
            best[i]         = std::min(best[i], static_cast<double>(stop - start));
        }
    }
    return best;
}

} // namespace chepp::nnue::layers

#endif // HWY_ONCE
