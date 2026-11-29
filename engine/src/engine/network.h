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
    NetworkHandle() noexcept {
        register_all_kernels(m_registry);
        auto layers = load_embedded_layers(m_registry);
        if (!layers) {
            fmt::println(stderr, "error: failed to load network: {}", layers.error());
            std::abort();
        }
        m_layers  = std::move(*layers);
        m_kernels = make_default_kernels(m_registry, m_layers);
    }

    NetworkHandle(const NetworkHandle&)            = delete;
    NetworkHandle& operator=(const NetworkHandle&) = delete;

    ~NetworkHandle() {
        m_worker = {}; // stop and join the tuning thread before the members it uses
    }

    [[nodiscard]] std::shared_ptr<Network> get() const noexcept {
        std::scoped_lock lock{m_mtx};
        return std::make_shared<Network>(m_kernels);
    }

    void print() const noexcept {
        std::scoped_lock lock{m_mtx};
        fmt::print(stdout, "{}", describe(m_layers, m_kernels));
    }

    bool tune() noexcept {
        if (m_tuning.exchange(true)) {
            fmt::println(stderr, "error: tuning is already running");
            return false;
        }
        m_worker = std::jthread([this](const std::stop_token& st) {
            auto res = make_best_kernels(m_registry, m_layers, st);
            if (res) {
                std::scoped_lock lock{m_mtx};
                m_kernels = std::move(*res);
                fmt::println(stdout, "info string tuning successful");
            } else {
                fmt::println(stdout, "info string tuning aborted");
            }
            m_tuning = false;
        });
        return true;
    }

    bool tune_sync() noexcept {
        if (m_tuning.exchange(true)) {
            fmt::println(stderr, "error: tuning is already running");
            return false;
        }
        auto res = make_best_kernels(m_registry, m_layers, std::stop_token{});
        if (res) {
            std::scoped_lock lock{m_mtx};
            m_kernels = std::move(*res);
        }
        m_tuning = false;
        return res.has_value();
    }

  private:
    KernelRegistry     m_registry{};
    Layers             m_layers{}; // immutable after construction
    Kernels            m_kernels{};
    mutable std::mutex m_mtx{};
    std::atomic_bool   m_tuning{false};
    std::jthread       m_worker{};
};

} // namespace chepp::nnue

#endif // CHEPP_ENGINE_NETWORK_H
