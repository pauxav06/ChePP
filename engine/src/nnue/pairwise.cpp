#include "arch.h"
#include "pairwise.h"
#include "registry.h"

#include <hwy/base.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "pairwise.cpp"
#include <hwy/foreach_target.h>

#include <hwy/highway.h>
#include "pairwise-inl.h"

#if HWY_ONCE

#include "registry-inl.h"

namespace chepp::nnue {

void register_pairwise_kernels(KernelRegistry& registry) noexcept {
    using S = PairwiseSimdConfig;
    // First config is the default before tuning.
    registry.register_kernels<arch::v9::Pairwise, S{2}, scalar_config, S{1}, S{4}, S{8}>();
}

} // namespace chepp::nnue

#endif // HWY_ONCE
