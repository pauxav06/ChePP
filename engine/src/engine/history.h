#ifndef HISTORY_H
#define HISTORY_H

#include "core.h"

#include <cassert>
#include <functional>

namespace chepp {
    template <typename T, T Range>
    class Bonus {
        static_assert(std::is_arithmetic_v<T>, "Bonus requires a numeric type");

      public:
        Bonus() : value_(0) {
        }
        explicit Bonus(T v) : value_(v) {
        }

        static constexpr T
        max() {
            return Range;
        }
        static constexpr T
        min() {
            return -Range;
        }

        Bonus
        operator<<(T newValue) {
            T clamped = std::clamp(newValue, -Range, Range);
            value_ += clamped - value_ * std::abs(clamped) / Range;
            return *this;
        }

        template <typename I>
        requires (std::is_arithmetic_v<I> && std::is_convertible_v<I, T> && std::is_signed_v<I>
                    && std::numeric_limits<I>::max() >= Range && std::numeric_limits<I>::min() <= -Range)
        Bonus
        operator<<(I newValue) {
            T clamped = static_cast<T>(std::clamp(newValue, static_cast<I>(-Range), static_cast<I>(Range)));
            value_ += clamped - value_ * std::abs(clamped) / Range;
            return *this;
        }

        T
        value() const {
            return value_;
        }
        void
        set(T v) {
            value_ = v;
        }

      private:
        T value_;
    };

    using HistoryBonus = Bonus<int16_t, 16000>;

    struct History {

        [[nodiscard]] HistoryBonus&
        at(const Position& position, const Move move) {
            assert(move.is_ok());
            return m_hist[idx(position.piece_at(move.from_sq()))][idx(move.to_sq())];
        }
        std::array<std::array<HistoryBonus, N_SQUARES>, N_PIECES> m_hist;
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
        [[nodiscard]] HistoryBonus&
        at(const Position& position, const Move move) {
            return m_hist[idx(position.piece_at(move.from_sq()))][idx(move.to_sq())][idx(position.captured_by_move(move))];
        }
        std::array<std::array<std::array<HistoryBonus, N_PIECES>, N_SQUARES>, N_PIECES> m_hist;
    };

    // Learns the average error of the static eval for a pawn structure and for each side's
    // non-pawn pieces, indexed by side to move. Entries are in 1/GRAIN centipawns.
    class CorrectionHistory {
      public:
        static constexpr int SIZE  = 16384;
        static constexpr int GRAIN = 256;
        static constexpr int LIMIT = 64 * GRAIN;

        [[nodiscard]] int
        correct(const Position& pos, const int raw_eval) const {
            const Keys k = keys(pos);
            const int  c = idx(pos.side_to_move());
            const int  total =
                2 * m_pawn[c][k.pawn] + m_non_pawn[c][0][k.non_pawn[0]] + m_non_pawn[c][1][k.non_pawn[1]];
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
        }

        void
        clear() {
            for (auto& t : m_pawn) t.fill(0);
            for (auto& side : m_non_pawn) {
                for (auto& t : side) t.fill(0);
            }
        }

      private:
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
            for (auto& row : quiet.m_hist) row.fill(HistoryBonus{});
            for (auto& rows : capture.m_hist) {
                for (auto& row : rows) row.fill(HistoryBonus{});
            }
            for (auto& rows : continuation.m_hist) {
                for (History& h : rows) {
                    for (auto& row : h.m_hist) row.fill(HistoryBonus{});
                }
            }
        }
    };

} // namespace chepp

#endif // HISTORY_H
