#ifndef TIME_MANAGER_H
#define TIME_MANAGER_H

#include "core.h"

#include <algorithm>
#include <array>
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
        uint64_t                  nodes{0};      // 0: no limit
        int                       mate{0};       // moves; 0: no mate search
        bool                      infinite{false};
        bool                      ponder{false}; // the clock starts at ponderhit
    };

    struct Params {
        int moves_to_go{14};          // assumed when the GUI does not send movestogo
        int min_time{1};              // ms
        int max_time{60 * 1000 * 60}; // ms
        int safety_margin{50};        // ms kept back for GUI / IO overhead
        int inc_pct{75};              // share of the increment added to the soft limit
        int hard_mult{4};             // hard limit = soft limit * hard_mult, capped by hard_max_pct
        int hard_max_pct{40};         // hard limit never exceeds this share of the remaining time

        // soft limit scaling after each iteration, in hundredths (search.cpp, time_scale)
        int iter_start_pct{60};                                   // no new iteration past this share of the scaled soft limit
        int easy_depth{8};                                        // easy move check from this depth on
        int easy_margin{150};                                     // every other move this much worse: easy move
        int easy_pct{40};                                         // soft limit scale of an easy move
        int scale_min_depth{6};                                   // no scaling before this depth
        std::array<int, 5> stability_pct{200, 130, 105, 90, 80}; // by iterations the best move stayed
        int node_base{150};                                       // node scale = (base - best move's node share) * mult
        int node_mult{135};
        int drop_div{100};                                        // drop scale = 1 + score drop / div, clamped
        int drop_min{90};
        int drop_max{160};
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
        m_nodes.store(0, std::memory_order_relaxed);
        // without any limit the result waits for stop, as for go infinite
        const bool no_limit = !m_hard_ms.has_value() && constraints.depth == UCIConstraints{}.depth && constraints.nodes == 0;
        m_hold.store(constraints.infinite || no_limit);
        m_stop.store(false, std::memory_order_relaxed);
    }

    // The search may report its result without waiting for stop (go infinite, go mate).
    void
    release() {
        m_hold.store(false);
    }

    // Whether a finished search must keep its bestmove until stop or ponderhit.
    [[nodiscard]] bool
    holding() const {
        return m_hold.load() || is_pondering();
    }

    // Every thread adds its nodes in batches; the node limit and the info lines read the total.
    void
    add_nodes(const uint64_t n) {
        m_nodes.fetch_add(n, std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t
    nodes() const {
        return m_nodes.load(std::memory_order_relaxed);
    }

    [[nodiscard]] int
    mate_limit() const {
        return m_constraints.mate;
    }

    // The predicted move was played: the limits apply from now on.
    void
    ponderhit() {
        const auto now       = std::chrono::steady_clock::now();
        const auto pondered  = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  now - std::chrono::steady_clock::time_point{std::chrono::steady_clock::duration{m_start.load()}})
                                  .count();
        m_start.store(now.time_since_epoch().count());
        m_pondering.store(false);
        // the ponder search already took longer than this move's budget: answer now
        if (m_soft_ms.has_value() && pondered >= *m_soft_ms) stop();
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

    [[nodiscard]] const Params&
    params() const {
        return m_params;
    }

    [[nodiscard]] bool
    has_time_limit() const {
        return m_hard_ms.has_value();
    }

    [[nodiscard]] int
    depth_limit() const {
        return m_hold.load() ? MAX_PLY - 1 : m_constraints.depth;
    }

    void
    update_time() {
        m_last = std::chrono::steady_clock::now();
        if (m_constraints.nodes != 0 && nodes() >= m_constraints.nodes) stop();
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

        // share of the clock one move may take: more when few moves remain before the next control
        const int max_pct = m_constraints.moves_to_go > 0
                                ? std::min(90, m_params.hard_max_pct + 50 / m_constraints.moves_to_go)
                                : m_params.hard_max_pct;
        const int cap  = std::max(m_params.min_time, usable * max_pct / 100);
        const int soft = std::min(usable / moves_to_go + inc * m_params.inc_pct / 100, cap);
        const int hard = std::min(soft * m_params.hard_mult, cap);

        m_soft_ms = std::clamp(soft, m_params.min_time, m_params.max_time);
        m_hard_ms = std::clamp(std::max(hard, *m_soft_ms), m_params.min_time, m_params.max_time);
    }

    Params                                m_params{};
    UCIConstraints                        m_constraints{};
    std::optional<int>                    m_soft_ms{};
    std::optional<int>                    m_hard_ms{};
    std::atomic<std::chrono::steady_clock::rep> m_start{};
    std::atomic<bool>                     m_pondering{false};
    std::atomic<bool>                     m_hold{false};
    std::atomic<uint64_t>                 m_nodes{0};
    std::chrono::steady_clock::time_point m_last{};
    std::atomic<bool>                     m_stop{false};
};

} // namespace chepp

#endif // TIME_MANAGER_H
