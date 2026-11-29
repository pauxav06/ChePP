#ifndef TIME_MANAGER_H
#define TIME_MANAGER_H

#include "core.h"

#include <algorithm>
#include <atomic>
#include <chrono>

namespace chepp {

// Decides when a search must stop. should_stop() is read by every search thread; update_time() is
// called by the main search thread, stop() by the UCI thread.
class TimeManager {
  public:
    struct UCIConstraints {
        int                       move_time{-1};
        std::array<int, N_COLORS> time{-1, -1};
        std::array<int, N_COLORS> inc{0, 0};
        int                       moves_to_go{-1};
        int                       depth{99};
    };

    struct Params {
        int moves_to_go{30};        // assumed when the GUI does not send movestogo
        int min_time{1};            // ms
        int max_time{60 * 1000 * 60}; // ms
        int safety_margin{200};     // ms kept back for GUI / IO overhead
    };

    TimeManager() = default;

    TimeManager(const TimeManager&)            = delete;
    TimeManager& operator=(const TimeManager&) = delete;

    void
    configure(const Params& params, const Color side, const UCIConstraints& constraints) {
        m_params      = params;
        m_constraints = constraints;
        m_budget_ms   = compute_budget_ms(side);
        m_stop.store(false, std::memory_order_relaxed);
    }

    void
    start() {
        m_start = std::chrono::steady_clock::now();
        m_last  = m_start;
        m_stop.store(false, std::memory_order_relaxed);
    }

    [[nodiscard]] bool
    should_stop() const {
        return m_stop.load(std::memory_order_relaxed);
    }

    void
    stop() {
        m_stop.store(true, std::memory_order_relaxed);
    }

    // Stops before starting an iteration deeper than the "go depth" limit.
    void
    update_depth(const int depth) {
        if (depth > m_constraints.depth) {
            stop();
        }
    }

    void
    update_time() {
        m_last = std::chrono::steady_clock::now();
        if (m_budget_ms.has_value() && elapsed_ms() >= *m_budget_ms) {
            stop();
        }
    }

    // Time between start() and the last update_time().
    [[nodiscard]] int64_t
    elapsed_ms() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(m_last - m_start).count();
    }

  private:
    // nullopt: no time limit (go depth / go infinite)
    [[nodiscard]] std::optional<int>
    compute_budget_ms(const Color side) const {
        const int margin = m_params.safety_margin;

        if (m_constraints.move_time > 0) {
            const int t = m_constraints.move_time;
            return std::max(m_params.min_time, t - std::min(margin, t / 4));
        }

        const int time_left = m_constraints.time[idx(side)];
        if (time_left < 0) {
            return std::nullopt;
        }

        const int inc         = m_constraints.inc[idx(side)];
        const int moves_to_go = m_constraints.moves_to_go > 0 ? m_constraints.moves_to_go : m_params.moves_to_go;
        // never plan to use more than what is left on the clock
        const int hard_limit = time_left - std::min(margin, time_left / 4);
        const int budget     = std::min(time_left / moves_to_go + inc - margin, hard_limit);
        return std::clamp(budget, m_params.min_time, m_params.max_time);
    }

    Params                                m_params{};
    UCIConstraints                        m_constraints{};
    std::optional<int>                    m_budget_ms{};
    std::chrono::steady_clock::time_point m_start{};
    std::chrono::steady_clock::time_point m_last{};
    std::atomic<bool>                     m_stop{false};
};

} // namespace chepp

#endif // TIME_MANAGER_H
