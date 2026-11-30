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
        bool                      ponder{false}; // the clock starts at ponderhit
    };

    struct Params {
        int moves_to_go{20};          // assumed when the GUI does not send movestogo
        int min_time{1};              // ms
        int max_time{60 * 1000 * 60}; // ms
        int safety_margin{50};        // ms kept back for GUI / IO overhead
        int inc_pct{75};              // share of the increment added to the soft limit
        int hard_mult{4};             // hard limit = soft limit * hard_mult, capped by hard_max_pct
        int hard_max_pct{40};         // hard limit never exceeds this share of the remaining time
    };

    TimeManager() = default;

    TimeManager(const TimeManager&)            = delete;
    TimeManager& operator=(const TimeManager&) = delete;

    void
    configure(const Params& params, const Color side, const UCIConstraints& constraints) {
        m_params      = params;
        m_constraints = constraints;
        compute_limits(side);
        m_last = std::chrono::steady_clock::now();
        m_start.store(m_last.time_since_epoch().count());
        m_pondering.store(constraints.ponder);
        m_stop.store(false, std::memory_order_relaxed);
    }

    // The predicted move was played: the limits apply from now on.
    void
    ponderhit() {
        m_start.store(std::chrono::steady_clock::now().time_since_epoch().count());
        m_pondering.store(false);
    }

    // Ends pondering without starting the limits (the GUI sent stop).
    void
    end_ponder() {
        m_pondering.store(false);
    }

    [[nodiscard]] bool
    is_pondering() const {
        return m_pondering.load();
    }

    [[nodiscard]] bool
    should_stop() const {
        return m_stop.load(std::memory_order_relaxed);
    }

    void
    stop() {
        m_stop.store(true, std::memory_order_relaxed);
    }

    [[nodiscard]] bool
    has_time_limit() const {
        return m_hard_ms.has_value();
    }

    [[nodiscard]] int
    depth_limit() const {
        return m_constraints.depth;
    }

    void
    update_time() {
        m_last = std::chrono::steady_clock::now();
        if (is_pondering()) return;
        if (m_hard_ms.has_value() && elapsed_ms() >= *m_hard_ms) {
            stop();
        }
    }

    // Called between iterations; scale stretches or shrinks the soft limit.
    [[nodiscard]] bool
    soft_limit_reached(const double scale) {
        m_last = std::chrono::steady_clock::now();
        return !is_pondering() && m_soft_ms.has_value() && static_cast<double>(elapsed_ms()) >= *m_soft_ms * scale;
    }

    // Time between configure() (or ponderhit()) and the last update_time().
    [[nodiscard]] int64_t
    elapsed_ms() const {
        const auto start = std::chrono::steady_clock::time_point{std::chrono::steady_clock::duration{m_start.load()}};
        return std::chrono::duration_cast<std::chrono::milliseconds>(m_last - start).count();
    }

  private:
    void
    compute_limits(const Color side) {
        m_soft_ms.reset();
        m_hard_ms.reset();
        const int margin = m_params.safety_margin;

        if (m_constraints.move_time > 0) {
            const int t = m_constraints.move_time;
            m_hard_ms   = std::max(m_params.min_time, t - std::min(margin, t / 4));
            return;
        }

        const int time_left = m_constraints.time[idx(side)];
        if (time_left < 0) {
            return;
        }

        const int inc         = m_constraints.inc[idx(side)];
        const int moves_to_go = m_constraints.moves_to_go > 0 ? m_constraints.moves_to_go : m_params.moves_to_go;
        const int usable      = std::max(m_params.min_time, time_left - std::min(margin, time_left / 4));

        const int soft = std::min(time_left / moves_to_go + inc * m_params.inc_pct / 100, usable);
        const int hard = std::min({soft * m_params.hard_mult, usable * m_params.hard_max_pct / 100, usable});

        m_soft_ms = std::clamp(soft, m_params.min_time, m_params.max_time);
        m_hard_ms = std::clamp(std::max(hard, *m_soft_ms), m_params.min_time, m_params.max_time);
    }

    Params                                m_params{};
    UCIConstraints                        m_constraints{};
    std::optional<int>                    m_soft_ms{};
    std::optional<int>                    m_hard_ms{};
    std::atomic<std::chrono::steady_clock::rep> m_start{};
    std::atomic<bool>                     m_pondering{false};
    std::chrono::steady_clock::time_point m_last{};
    std::atomic<bool>                     m_stop{false};
};

} // namespace chepp

#endif // TIME_MANAGER_H
