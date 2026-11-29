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

} // namespace chepp

#endif // HISTORY_H
