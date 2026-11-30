#ifndef MOVE_ORDERING_H
#define MOVE_ORDERING_H

#include "core.h"
#include "history.h"
#include "search_stack.h"

namespace chepp {
    struct MoveSelector {

        enum class Stage { Search, QSearch, ProbCut };

        struct Params {
            int tt_bonus        = 20'000'000;
            int killer1_bonus   = 9'000'000;
            int killer2_bonus   = 8'000'000;
            int good_capture    = 10'000'000;
        };

        // The TT move is returned first, checked against the position, before the other moves are
        // generated. tactical_only keeps captures and promotions.
        MoveSelector(const Stage              stage,
                     const SearchStack::Node& ss,
                     const Params&            params,
                     const bool               tactical_only,
                     const Move               tt_move = Move::none())
            : m_stage(stage), m_ss(ss), m_params(params), m_tt_move(tt_move), m_tactical_only(tactical_only) {
            const Position& pos = m_ss.position();
            m_tt_pending        = tt_move.is_ok() && is_pseudo_legal(pos, tt_move) &&
                           (!tactical_only || pos.is_tactical(tt_move)) && is_legal(pos, tt_move);
        }

        [[nodiscard]] bool
        has_next() {
            if (m_tt_pending) return true;
            if (!m_generated) generate();
            return m_remaining > 0;
        }

        std::pair<Move, MoveScoreT>
        next() {
            assert(has_next());
            if (m_tt_pending) {
                m_tt_pending = false;
                return {m_tt_move, m_params.tt_bonus};
            }

            size_t     best_idx   = 0;
            MoveScoreT best_score = m_list[0].score;
            for (size_t i = 1; i < m_remaining; ++i) {
                if (m_list[i].score > best_score) {
                    best_score = m_list[i].score;
                    best_idx   = i;
                }
            }

            --m_remaining;
            std::swap(m_list[best_idx], m_list[m_remaining]);
            return {m_list[m_remaining].move, m_list[m_remaining].score};
        }

        struct iterator {
            using value_type        = std::pair<Move, MoveScoreT>;
            using reference         = value_type;
            using pointer           = void;
            using difference_type   = std::ptrdiff_t;
            using iterator_category = std::input_iterator_tag;

            explicit iterator(MoveSelector* stream) : m_stream(stream) {
            }

            value_type
            operator*() const {
                return m_stream->next();
            }

            iterator&
            operator++() {
                return *this;
            }
            void
            operator++(int) {
                ++(*this);
            }

            bool
            operator!=(const iterator&) const {
                return m_stream && m_stream->has_next();
            }

          private:
            MoveSelector* m_stream;
        };

        iterator
        begin() {
            return iterator(this);
        }
        iterator
        end() {
            return iterator(nullptr);
        }

        [[nodiscard]] const Params&
        params() const {
            return m_params;
        }

      private:
        MoveScoreT
        score_move(const Move m) const {
            const Piece attacker = m_ss.position->piece_at(m.from_sq());
            const Piece victim   = m_ss.position->is_capture(m) ? m_ss.position->captured_by_move(m) : NO_PIECE;

            MoveScoreT score = 0;

            switch (m_stage) {
                case Stage::Search: {
                    if (m == m_ss.killer1) {
                        score += m_params.killer1_bonus;
                        break;
                    }
                    if (m == m_ss.killer2) {
                        score += m_params.killer2_bonus;
                        break;
                    }
                    if (m_ss.position->is_quiet(m)) {
                        score += m_ss.history->at(m_ss.position(), m).value();
                        if (m_ss.continuation_history != nullptr) score += m_ss.continuation_history->at(m_ss.position(), m).value();
                        if (m_ss.prev != nullptr && m_ss.prev->continuation_history != nullptr)
                            score += m_ss.prev->continuation_history->at(m_ss.position(), m).value();
                        break;
                    }
                }
                    [[fallthrough]];
                case Stage::ProbCut:
                case Stage::QSearch: {
                    if (victim != NO_PIECE) {
                        score += mvv_lva(type_of(attacker), type_of(victim)) + HistoryBonus::max() +
                                 m_params.good_capture * as_int(see(m_ss.position(), m) > -107) +
                                 m_ss.capture_history->at(m_ss.position(), m).value();
                    }
                    if (m.type_of() == PROMOTION) {
                        // queen promotions rank with good captures, under-promotions last
                        score += m.promotion_type() == QUEEN ? m_params.good_capture + piece_value(QUEEN)
                                                             : -m_params.good_capture;
                    }
                }
            }
            return score;
        }

        static int
        mvv_lva(const PieceType attacker, const PieceType victim) {
            return static_cast<int>(idx(victim)) * 10 + static_cast<int>(idx(KING) - idx(attacker));
        }

        void
        generate() {
            m_generated         = true;
            const Position& pos = m_ss.position();
            for (const Move m : pseudo_legal_moves(pos)) {
                if (m == m_tt_move || (m_tactical_only && !pos.is_tactical(m)) || !is_legal(pos, m)) continue;
                m_list.push_back({m, score_move(m)});
            }
            m_remaining = m_list.size();
        }

        Stage                    m_stage;
        const SearchStack::Node& m_ss;
        const Params&            m_params;
        Move                     m_tt_move;
        bool                     m_tactical_only;
        bool                     m_tt_pending{false};
        bool                     m_generated{false};
        ScoredMoveList           m_list;
        size_t                   m_remaining{0};
    };
} // namespace chepp

#endif // MOVE_ORDERING_H
