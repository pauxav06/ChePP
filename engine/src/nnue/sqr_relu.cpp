#include "arch.h"
#include "registry.h"
#include "sqr_relu.h"

#include <hwy/base.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "sqr_relu.cpp"
#include <hwy/foreach_target.h>

#include <hwy/highway.h>
#include "sqr_relu-inl.h"

#if HWY_ONCE

#include "registry-inl.h"

namespace chepp::nnue {

void register_sqr_relu_kernels(KernelRegistry& registry) noexcept {
    using S = SqrClippedReluSimdConfig;
    // First config is the default before tuning.
    registry.register_kernels<arch::v9::SqrRelu0, S{1}, scalar_config>();
}

} // namespace chepp::nnue

#endif // HWY_ONCE
