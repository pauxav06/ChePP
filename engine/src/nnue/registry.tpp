#ifndef CHEPP_NNUE_REGISTRY_TPP
#define CHEPP_NNUE_REGISTRY_TPP

#include "registry.h"

namespace chepp::nnue {

template <typename Op>
KernelRegistry::OpEntry<Op>& KernelRegistry::get_or_create() noexcept {
    auto [it, inserted] = m_ops.try_emplace(typeid(Op));
    if (inserted) {
        OpEntry<Op> entry{};
        entry.make_layer = +[]() noexcept -> std::unique_ptr<Layer<Op>> { return std::make_unique<LayerDef<Op>>(); };
        entry.benchmark  = +[](const Kernel<Op>& kernel, const Samples<Sample<Op>> samples) noexcept {
            return BenchmarkDef<Op>::make_closure(kernel, samples);
        };
        it->second = std::move(entry);
    }
    return *std::any_cast<OpEntry<Op>>(&it->second);
}

template <typename Op, HwyTarget target, auto cfg>
void KernelRegistry::register_kernel() noexcept {
    if constexpr (HasTargetKernel<target, Op, cfg>) {
        using Impl = TargetKernel<target, Op, cfg>;

        // Skip configs that resolve to the scalar kernel (HWY_SCALAR fallback).
        constexpr bool is_scalar_cfg = std::is_same_v<std::remove_cvref_t<decltype(cfg)>, ScalarConfig>;
        if constexpr (!is_scalar_cfg && std::is_same_v<Impl, TargetKernel<target, Op, scalar_config>>) {
            return;
        } else {
            std::scoped_lock lock{m_mtx};
            auto&            list = get_or_create<Op>().kernels[target];
            const RuntimeValue key{cfg};
            const bool         exists = std::any_of(
                list.begin(), list.end(), [&](const auto& entry) { return entry.first == key; });
            if (!exists) {
                list.emplace_back(key, +[](const Layer<Op>& layer) noexcept -> std::unique_ptr<Kernel<Op>> {
                    return std::make_unique<Impl>(layer);
                });
            }
        }
    }
}

} // namespace chepp::nnue

#endif // CHEPP_NNUE_REGISTRY_TPP
