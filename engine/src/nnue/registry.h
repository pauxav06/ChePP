#ifndef CHEPP_NNUE_REGISTRY_H
#define CHEPP_NNUE_REGISTRY_H

#include "layer.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <typeindex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace chepp::nnue {

using namespace layers;

template <typename Op>
using KernelPtr = std::shared_ptr<const Kernel<Op>>;

template <typename Op>
using LayerPtr = std::unique_ptr<Layer<Op>>;

class KernelRegistry {
  public:
    template <typename Op>
    using KernelFactory = std::unique_ptr<Kernel<Op>> (*)(const Layer<Op>&) noexcept;

    template <typename Op>
    using LayerFactory = std::unique_ptr<Layer<Op>> (*)() noexcept;

    template <typename Op>
    using Sample = typename SampleType<Op>::type;

    template <typename Op>
    using BenchmarkFn = BenchmarkClosure (*)(const Kernel<Op>&, Samples<Sample<Op>>) noexcept;

    template <typename Op>
    [[nodiscard]] LayerPtr<Op> make_layer() const noexcept {
        std::scoped_lock lock{m_mtx};
        const auto*      e = find<Op>();
        return e != nullptr ? e->make_layer() : nullptr;
    }

    template <typename Op, typename Cfg>
    [[nodiscard]] KernelPtr<Op> make_kernel(const Layer<Op>& layer, const HwyTarget target, const Cfg& cfg) const
        noexcept {
        const RuntimeValue key{cfg};
        KernelFactory<Op>  factory{};
        {
            std::scoped_lock lock{m_mtx};
            if (const auto* e = find<Op>(); e != nullptr) {
                factory = e->find(target, key);
            }
        }
        return factory != nullptr ? KernelPtr<Op>{factory(layer)} : nullptr;
    }

    template <typename Op>
    [[nodiscard]] KernelPtr<Op> make_default_kernel(const Layer<Op>& layer) const noexcept {
        KernelFactory<Op> factory{};
        {
            std::scoped_lock lock{m_mtx};
            if (const auto* e = find<Op>(); e != nullptr) {
                const auto target = dispatch_target();
                if (e->default_config.has_value()) {
                    factory = e->find(target, *e->default_config);
                }
                if (factory == nullptr) {
                    factory = e->find(target, RuntimeValue{scalar_config});
                }
            }
        }
        return factory != nullptr ? KernelPtr<Op>{factory(layer)} : nullptr;
    }

    template <typename Op>
    [[nodiscard]] std::vector<KernelPtr<Op>> make_all_kernels(const Layer<Op>& layer,
                                                              const HwyTarget  targets = ~HwyTarget{0}) const
        noexcept {
        std::vector<KernelPtr<Op>> res{};
        for (const auto factory : factories<Op>(targets)) {
            res.emplace_back(factory(layer));
        }
        return res;
    }

    template <typename Op, typename F>
    void visit_kernels(const Layer<Op>& layer, F&& f, const HwyTarget targets = ~HwyTarget{0}) const noexcept {
        for (const auto factory : factories<Op>(targets)) {
            const auto kernel = factory(layer);
            f(*kernel);
        }
    }

    // Benchmarks every kernel on `samples` of real inputs (synthetic ones when empty). The default kernel is kept
    // unless another one is faster by more than `min_gain`.
    template <typename Op>
    [[nodiscard]] KernelPtr<Op> make_best_kernel(const Layer<Op>&           layer,
                                                 const std::stop_token&     stop_token,
                                                 const Samples<Sample<Op>> samples = {}) const noexcept {
        constexpr double  min_gain = 0.03;
        BenchmarkFn<Op>   bench{};
        KernelFactory<Op> default_factory{};
        {
            std::scoped_lock lock{m_mtx};
            if (const auto* e = find<Op>(); e != nullptr) {
                bench = e->benchmark;
                if (e->default_config.has_value()) {
                    default_factory = e->find(dispatch_target(), *e->default_config);
                }
            }
        }
        if (bench == nullptr) {
            return nullptr;
        }
        std::vector<KernelPtr<Op>>    kernels{};
        std::vector<BenchmarkClosure> closures{};
        std::optional<Usize>          base{};
        for (const auto factory : factories<Op>(~HwyTarget{0})) {
            if (factory == default_factory) {
                base = kernels.size();
            }
            kernels.emplace_back(factory(layer));
            closures.push_back(bench(*kernels.back(), samples));
        }
        const auto costs = time_closures(closures, stop_token);
        if (costs.empty()) {
            return nullptr;
        }
        Usize best = base.value_or(0);
        for (Usize i = 0; i < costs.size(); ++i) {
            if (costs[i] < costs[best]) {
                best = i;
            }
        }
        if (base.has_value() && costs[best] > costs[*base] * (1.0 - min_gain)) {
            best = *base;
        }
        return kernels[best];
    }

    template <typename Op, auto... cfgs>
    void register_kernels() noexcept;

    template <typename Op, HwyTarget target, auto cfg>
    void register_kernel() noexcept;

  private:
    template <typename Op>
    struct OpEntry {
        LayerFactory<Op>                                                        make_layer{};
        BenchmarkFn<Op>                                                         benchmark{};
        std::optional<RuntimeValue>                                             default_config{};
        Map<HwyTarget, std::vector<std::pair<RuntimeValue, KernelFactory<Op>>>> kernels{};

        [[nodiscard]] KernelFactory<Op> find(const HwyTarget target, const RuntimeValue& cfg) const noexcept {
            const auto per_target = kernels.find(target);
            if (per_target == kernels.end()) {
                return nullptr;
            }
            for (const auto& [key, factory] : per_target->second) {
                if (key == cfg) {
                    return factory;
                }
            }
            return nullptr;
        }
    };

    template <typename Op>
    [[nodiscard]] const OpEntry<Op>* find() const noexcept {
        const auto it = m_ops.find(typeid(Op));
        return it == m_ops.end() ? nullptr : std::any_cast<OpEntry<Op>>(&it->second);
    }

    template <typename Op>
    OpEntry<Op>& get_or_create() noexcept;

    template <typename Op>
    [[nodiscard]] std::vector<KernelFactory<Op>> factories(const HwyTarget targets) const noexcept {
        std::scoped_lock               lock{m_mtx};
        std::vector<KernelFactory<Op>> res{};
        if (const auto* e = find<Op>(); e != nullptr) {
            const auto valid = supported_targets() & targets;
            for (const auto& [target, per_target] : e->kernels) {
                if ((valid & target) != 0) {
                    for (const auto& [_, factory] : per_target) {
                        res.push_back(factory);
                    }
                }
            }
        }
        return res;
    }

    mutable std::mutex              m_mtx;
    Map<std::type_index, std::any>  m_ops{};
};

} // namespace chepp::nnue

#endif // CHEPP_NNUE_REGISTRY_H
