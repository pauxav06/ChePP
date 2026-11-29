#include "accumulator.h"
#include "arch.h"
#include "registry.h"

#include <hwy/base.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "accumulator.cpp"
#include <hwy/foreach_target.h>

#include <hwy/highway.h>
#include "accumulator-inl.h"

#if HWY_ONCE

#include "registry-inl.h"

namespace chepp::nnue {

void register_accumulator_kernels(KernelRegistry& registry) noexcept {
    using S = AccumulatorSimdConfig;
    // First config is the default before tuning.
    registry.register_kernels<arch::Accum, S{8}, scalar_config, S{1}, S{2}, S{4}, S{16}, S{32}>();
    registry.register_kernels<arch::Psqt, S{1}, scalar_config, S{2}>();
}

} // namespace chepp::nnue

#endif // HWY_ONCE
