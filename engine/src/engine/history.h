#ifndef HISTORY_H
#define HISTORY_H

#include "core.h"

#include <cassert>
#include <utility>

namespace chepp {
    // A history score bounded by +-LIMIT: an update moves it by the bonus, less the closer it
    // already is to the bound in that direction.
    class HistoryEntry {
      public:
        static constexpr int LIMIT = 16000;

        void
        update(const int bonus) {
            const int b = std::clamp(bonus, -LIMIT, LIMIT);
            m_value     = static_cast<int16_t>(m_value + b - m_value * std::abs(b) / LIMIT);
        }

        [[nodiscard]] int
        value() const {
            return m_value;
        }

      private:
        int16_t m_value{0};
    };

    struct History {

        [[nodiscard]] HistoryEntry&
        at(const Position& position, const Move move) {
            assert(move.is_ok());
            return m_hist[idx(position.piece_at(move.from_sq()))][idx(move.to_sq())];
        }
        std::array<std::array<HistoryEntry, N_SQUARES>, N_PIECES> m_hist;
    };

    struct ContinuationHistory {
        History&
        get_relevant_history(const Position& position) {
            const Move move = position.move();
            assert(move.is_ok());
            return m_hist[idx(position.moved())][idx(move.to_sq())];
        }
        std::array<std::array<History, N_SQUARES>, N_PIECES> m_hist;
    };

    struct CaptureHistory {
        [[nodiscard]] HistoryEntry&
        at(const Position& position, const Move move) {
            return m_hist[idx(position.piece_at(move.from_sq()))][idx(move.to_sq())][idx(position.captured_by_move(move))];
        }
        std::array<std::array<std::array<HistoryEntry, N_PIECES>, N_SQUARES>, N_PIECES> m_hist;
    };

    // Learns the average error of the static eval for a pawn structure, for each side's non-pawn
    // pieces and for the move that led to the position, indexed by side to move. Entries are in
    // 1/GRAIN centipawns.
    class CorrectionHistory {
      public:
        static constexpr int SIZE  = 16384;
        static constexpr int GRAIN = 256;
        static constexpr int LIMIT = 64 * GRAIN;

        [[nodiscard]] int
        correct(const Position& pos, const int raw_eval) const {
            const Keys k = keys(pos);
            const int  c = idx(pos.side_to_move());
            int        total =
                2 * m_pawn[c][k.pawn] + m_non_pawn[c][0][k.non_pawn[0]] + m_non_pawn[c][1][k.non_pawn[1]];
            if (const int16_t* cont = continuation(pos); cont != nullptr) total += *cont;
            return std::clamp(raw_eval + total / (2 * GRAIN), MATED_IN_MAX_PLY + 1, MATE_IN_MAX_PLY - 1);
        }

        void
        update(const Position& pos, const int depth, const int error) {
            const Keys k      = keys(pos);
            const int  c      = idx(pos.side_to_move());
            const int  weight = std::min(depth + 1, 16);
            const int  target = std::clamp(error, -LIMIT / GRAIN, LIMIT / GRAIN) * GRAIN;
            blend(m_pawn[c][k.pawn], target, weight);
            blend(m_non_pawn[c][0][k.non_pawn[0]], target, weight);
            blend(m_non_pawn[c][1][k.non_pawn[1]], target, weight);
            if (int16_t* cont = continuation(pos); cont != nullptr) blend(*cont, target, weight);
        }

        void
        clear() {
            for (auto& t : m_pawn) t.fill(0);
            for (auto& side : m_non_pawn) {
                for (auto& t : side) t.fill(0);
            }
            for (auto& side : m_continuation) {
                for (auto& t : side) t.fill(0);
            }
        }

      private:
        // entry of the move that led to `pos`; nullptr at the root and after a null move
        [[nodiscard]] const int16_t*
        continuation(const Position& pos) const {
            if (!pos.move().is_ok()) return nullptr;
            return &m_continuation[idx(pos.side_to_move())][idx(pos.moved())][idx(pos.move().to_sq())];
        }
        [[nodiscard]] int16_t*
        continuation(const Position& pos) {
            return const_cast<int16_t*>(std::as_const(*this).continuation(pos));
        }

        struct Keys {
            std::size_t                pawn;
            std::array<std::size_t, 2> non_pawn;
        };

        [[nodiscard]] static std::size_t
        mix(uint64_t a, uint64_t b) {
            uint64_t h = a * 0x9E3779B97F4A7C15ULL ^ (b + 0xC2B2AE3D27D4EB4FULL) * 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 29;
            return static_cast<std::size_t>(h % SIZE);
        }

        [[nodiscard]] static Keys
        keys(const Position& pos) {
            const Bitboard minors = pos.occupancy(KNIGHT, BISHOP);
            const Bitboard majors = pos.occupancy(ROOK, QUEEN, KING);
            Keys           k{};
            k.pawn = mix(pos.occupancy(WHITE, PAWN).value(), pos.occupancy(BLACK, PAWN).value());
            for (const Color c : COLORS) {
                const Bitboard own = pos.occupancy(c);
                k.non_pawn[idx(c)] = mix((minors & own).value(), (majors & own).value());
            }
            return k;
        }

        static void
        blend(int16_t& entry, const int target, const int weight) {
            const int v = (entry * (256 - weight) + target * weight) / 256;
            entry       = static_cast<int16_t>(std::clamp(v, -LIMIT, LIMIT));
        }

        std::array<std::array<int16_t, SIZE>, N_COLORS>                       m_pawn{};
        std::array<std::array<std::array<int16_t, N_SQUARES>, N_PIECES>, N_COLORS> m_continuation{};
        std::array<std::array<std::array<int16_t, SIZE>, N_COLORS>, N_COLORS> m_non_pawn{};
    };

    // What a search thread learns. Correction history is kept from one search to the next, the
    // move ordering histories start empty for each search.
    struct Histories {
        History             quiet{};
        CaptureHistory      capture{};
        ContinuationHistory continuation{};
        CorrectionHistory   correction{};

        void
        clear() {
            clear_move_ordering();
            correction.clear();
        }

        void
        clear_move_ordering() {
            for (auto& row : quiet.m_hist) row.fill(HistoryEntry{});
            for (auto& rows : capture.m_hist) {
                for (auto& row : rows) row.fill(HistoryEntry{});
            }
            for (auto& rows : continuation.m_hist) {
                for (History& h : rows) {
                    for (auto& row : h.m_hist) row.fill(HistoryEntry{});
                }
            }
        }
    };

} // namespace chepp

#endif // HISTORY_H
