#include "layer.h"

#if defined(CHEPP_LAYER_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CHEPP_LAYER_INL_H_
#undef CHEPP_LAYER_INL_H_
#else
#define CHEPP_LAYER_INL_H_
#endif

#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace chepp::nnue::layers::HWY_NAMESPACE {

// Kernel implementations: X-inl.h partially specializes this for (Op family, config type).
// The primary template marks "no implementation for this (Op, cfg)".
template <typename Op, auto cfg>
struct KernelDef {
    static constexpr bool unavailable = true;
};

template <typename Op, auto cfg>
concept IsSpecializedKernel = !requires { KernelDef<Op, cfg>::unavailable; };

} // namespace chepp::nnue::layers::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

namespace chepp::nnue::layers {

template <typename Op, auto cfg>
    requires HWY_NAMESPACE::IsSpecializedKernel<Op, cfg>
struct KernelTargetBinder<HWY_TARGET, Op, cfg> {
    using type = HWY_NAMESPACE::KernelDef<Op, cfg>;
};

// On HWY_SCALAR, configs without an implementation resolve to the scalar kernel.
template <typename Op, auto cfg>
    requires(!HWY_NAMESPACE::IsSpecializedKernel<Op, cfg> && HWY_TARGET == HWY_SCALAR &&
             HWY_NAMESPACE::IsSpecializedKernel<Op, scalar_config>)
struct KernelTargetBinder<HWY_TARGET, Op, cfg> {
    using type = HWY_NAMESPACE::KernelDef<Op, scalar_config>;
};

} // namespace chepp::nnue::layers

#endif
