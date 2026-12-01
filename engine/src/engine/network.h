#ifndef CHEPP_ENGINE_NETWORK_H
#define CHEPP_ENGINE_NETWORK_H

#include "core.h"
#include "nnue.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <thread>

namespace chepp::nnue {

class NetworkHandle {
  public:
    NetworkHandle(std::unique_ptr<KernelRegistry> registry, Layers layers, Kernels kernels) noexcept
        : m_registry(std::move(registry)), m_layers(std::move(layers)), m_kernels(std::move(kernels)) {}

    // Registers all kernels, loads the network embedded in the binary and selects the default kernels.
    [[nodiscard]] static Result<std::unique_ptr<NetworkHandle>>
    load_embedded() noexcept {
        auto registry = std::make_unique<KernelRegistry>();
        register_all_kernels(*registry);
        auto layers = load_embedded_layers(*registry);
        if (!layers) {
            return tl::unexpected{std::move(layers.error())};
        }
        auto kernels = make_default_kernels(*registry, *layers);
        return std::make_unique<NetworkHandle>(std::move(registry), std::move(*layers), std::move(kernels));
    }

    NetworkHandle(const NetworkHandle&)            = delete;
    NetworkHandle& operator=(const NetworkHandle&) = delete;

    ~NetworkHandle() {
        m_worker = {}; // stop and join the tuning thread before the members it uses
    }

    // changes whenever the kernels change, so networks made by get() can be renewed
    [[nodiscard]] uint64_t version() const noexcept { return m_version.load(); }

    [[nodiscard]] std::shared_ptr<Network> get() const noexcept {
        std::scoped_lock lock{m_mtx};
        auto             network = std::make_shared<Network>(m_kernels);
        network->capture(m_capture);
        return network;
    }

    // Networks made by get() record their layer inputs into `samples` (single-threaded use); nullptr stops it.
    void capture(LayerSamples* samples) noexcept {
        std::scoped_lock lock{m_mtx};
        m_capture = samples;
        ++m_version;
    }

    void print() const noexcept {
        std::scoped_lock lock{m_mtx};
        fmt::print(stdout, "{}", describe(m_layers, m_kernels));
    }

    bool tune(LayerSamples samples) noexcept {
        if (m_tuning.exchange(true)) {
            fmt::println(stdout, "info string error: tuning is already running");
            return false;
        }
        m_worker = std::jthread([this, samples = std::move(samples)](const std::stop_token& st) {
            auto res = make_best_kernels(*m_registry, m_layers, samples, st);
            if (res) {
                std::scoped_lock lock{m_mtx};
                m_kernels = std::move(*res);
                ++m_version;
                fmt::println(stdout, "info string tuning successful");
            } else {
                fmt::println(stdout, "info string tuning aborted");
            }
            m_tuning = false;
        });
        return true;
    }

    bool tune_sync(const LayerSamples& samples) noexcept {
        if (m_tuning.exchange(true)) {
            fmt::println(stdout, "info string error: tuning is already running");
            return false;
        }
        auto res = make_best_kernels(*m_registry, m_layers, samples, std::stop_token{});
        if (res) {
            std::scoped_lock lock{m_mtx};
            m_kernels = std::move(*res);
            ++m_version;
        }
        m_tuning = false;
        return res.has_value();
    }

  private:
    std::unique_ptr<KernelRegistry> m_registry;
    Layers             m_layers{}; // immutable after construction
    Kernels            m_kernels{};
    LayerSamples*      m_capture{nullptr};
    mutable std::mutex m_mtx{};
    std::atomic_bool   m_tuning{false};
    std::atomic<uint64_t> m_version{0};
    std::jthread       m_worker{};
};

} // namespace chepp::nnue

#endif // CHEPP_ENGINE_NETWORK_H
