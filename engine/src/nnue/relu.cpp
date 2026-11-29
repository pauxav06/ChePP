#include "arch.h"
#include "registry.h"
#include "relu.h"

#include <hwy/base.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "relu.cpp"
#include <hwy/foreach_target.h>

#include <hwy/highway.h>
#include "relu-inl.h"

#if HWY_ONCE

#include "registry-inl.h"

namespace chepp::nnue {

void register_relu_kernels(KernelRegistry& registry) noexcept {
    using S = ClippedReluSimdConfig;
    // First config is the default before tuning.
    registry.register_kernels<arch::Relu0, S{4}, scalar_config, S{1}, S{2}, S{8}, S{16}>();
    registry.register_kernels<arch::Relu1, S{1}, scalar_config>();
    registry.register_kernels<arch::Relu2, S{1}, scalar_config>();
}

} // namespace chepp::nnue

#endif // HWY_ONCE
