#ifndef MOVE_ORDERING_H
#define MOVE_ORDERING_H

#include "core.h"
#include "history.h"
#include "search_stack.h"

#include <optional>

namespace chepp {
    // Hands out the moves of a node best score first. The TT move is checked against the position
    // and returned before the other moves are generated.
    class MoveSelector {
      public:
        enum class Stage { Search, QSearch, ProbCut };

        struct Params {
            int tt_bonus      = 20'000'000;
            int killer1_bonus = 9'000'000;
            int killer2_bonus = 8'000'000;
            int good_capture  = 10'000'000;

            bool operator==(const Params&) const = default;
        };

        struct Pick {
            Move move;
            int  score;
        };

        // tactical_only keeps captures and promotions
        MoveSelector(const Stage              stage,
                     const SearchStack::Node& ss,
                     Histories&               histories,
                     const Params&            params,
                     const bool               tactical_only,
                     const Move               tt_move)
            : m_stage(stage), m_ss(ss), m_histories(histories), m_params(params), m_tt_move(tt_move), m_tactical_only(tactical_only) {
            const Position& pos = m_ss.position();
            m_tt_pending        = tt_move.is_ok() && is_pseudo_legal(pos, tt_move) &&
                           (!tactical_only || pos.is_tactical(tt_move)) && is_legal(pos, tt_move);
        }

        [[nodiscard]] std::optional<Pick>
        next() {
            if (m_tt_pending) {
                m_tt_pending = false;
                return Pick{m_tt_move, m_params.tt_bonus};
            }
            if (!m_generated) {
                generate();
            }
            if (m_remaining == 0) {
                return std::nullopt;
            }

            size_t best = 0;
            for (size_t i = 1; i < m_remaining; ++i) {
                if (m_scores[i] > m_scores[best]) best = i;
            }
            --m_remaining;
            std::swap(m_moves[best], m_moves[m_remaining]);
            std::swap(m_scores[best], m_scores[m_remaining]);
            return Pick{m_moves[m_remaining], m_scores[m_remaining]};
        }

        [[nodiscard]] const Params&
        params() const {
            return m_params;
        }

      private:
        void
        generate() {
            m_generated         = true;
            const Position& pos = m_ss.position();
            for (const Move m : pseudo_legal_moves(pos)) {
                if (m == m_tt_move || (m_tactical_only && !pos.is_tactical(m)) || !is_legal(pos, m)) continue;
                m_moves[m_remaining]  = m;
                m_scores[m_remaining] = score(m);
                ++m_remaining;
            }
        }

        [[nodiscard]] int
        score(const Move m) const {
            const Position& pos = m_ss.position();
            if (m_stage == Stage::Search) {
                if (m == m_ss.killer1) return m_params.killer1_bonus;
                if (m == m_ss.killer2) return m_params.killer2_bonus;
                if (pos.is_quiet(m)) return quiet_score(pos, m);
            }

            int score = 0;
            if (pos.is_capture(m)) {
                const PieceType attacker = type_of(pos.piece_at(m.from_sq()));
                const PieceType victim   = type_of(pos.captured_by_move(m));
                score += mvv_lva(attacker, victim) + HistoryEntry::LIMIT +
                         m_params.good_capture * as_int(see(pos, m) > -107) + m_histories.capture.at(pos, m).value();
            }
            if (m.type_of() == PROMOTION) {
                // queen promotions rank with good captures, under-promotions last
                score += m.promotion_type() == QUEEN ? m_params.good_capture + piece_value(QUEEN) : -m_params.good_capture;
            }
            return score;
        }

        [[nodiscard]] int
        quiet_score(const Position& pos, const Move m) const {
            int score = m_histories.quiet.at(pos, m).value();
            if (m_ss.continuation_history != nullptr) score += m_ss.continuation_history->at(pos, m).value();
            if (m_ss.prev != nullptr && m_ss.prev->continuation_history != nullptr)
                score += m_ss.prev->continuation_history->at(pos, m).value();
            return score;
        }

        static int
        mvv_lva(const PieceType attacker, const PieceType victim) {
            return static_cast<int>(idx(victim)) * 10 + static_cast<int>(idx(KING) - idx(attacker));
        }

        Stage                    m_stage;
        const SearchStack::Node& m_ss;
        Histories&               m_histories;
        const Params&            m_params;
        Move                     m_tt_move;
        bool                     m_tactical_only;
        bool                     m_tt_pending{false};
        bool                     m_generated{false};
        std::array<Move, MAX_MOVES> m_moves;
        std::array<int, MAX_MOVES>  m_scores;
        size_t                      m_remaining{0};
    };
} // namespace chepp

#endif // MOVE_ORDERING_H
