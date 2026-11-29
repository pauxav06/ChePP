#ifndef CHEPP_NNUE_REGISTRY_INL_H
#define CHEPP_NNUE_REGISTRY_INL_H

// Include after foreach_target.h (in the HWY_ONCE section) of a TU that compiled the kernels.

#include "registry.tpp"

#include <hwy/targets.h>

namespace chepp::nnue {

template <typename Op, auto... cfgs>
void KernelRegistry::register_kernels() noexcept {
    static_assert(sizeof...(cfgs) > 0, "register at least one config");

#define CHEPP_REGISTER_TARGET(TARGET, NAMESPACE) (register_kernel<Op, TARGET, cfgs>(), ...);
    HWY_VISIT_TARGETS(CHEPP_REGISTER_TARGET)
#undef CHEPP_REGISTER_TARGET

    constexpr auto default_cfg = std::get<0>(std::tuple{cfgs...});
    std::scoped_lock lock{m_mtx};
    get_or_create<Op>().default_config.emplace(default_cfg);
}

} // namespace chepp::nnue

#endif // CHEPP_NNUE_REGISTRY_INL_H
