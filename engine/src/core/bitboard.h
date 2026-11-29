#ifndef BITBOARD_H_INCLUDED
#define BITBOARD_H_INCLUDED

#include "types.h"
#include "utils.h"
#include "ranges.h"
#include "span.h"

#include <array>
#include <cassert>
#include <cstdlib>
#include <functional>
#include <hedley.h>
#include <mutex>
#include <random>
#include <string>

#if defined(__BMI2__)
#define USE_PEXT 1
#include <immintrin.h>
#else
#define USE_PEXT 0
#endif

namespace chepp {
    // Gathers the bits of `val` selected by `mask` into the low bits of the result.
    [[nodiscard]] HEDLEY_ALWAYS_INLINE uint64_t
    pext(const uint64_t val, uint64_t mask) noexcept {
#if USE_PEXT
        return _pext_u64(val, mask);
#else
        uint64_t res = 0;
        for (uint64_t bit = 1; mask != 0; bit <<= 1) {
            const uint64_t lowest = mask & -mask;
            if ((val & lowest) != 0) res |= bit;
            mask ^= lowest;
        }
        return res;
#endif
    }

    class Bitboard {
      public:
        using U64 = std::uint64_t;

        static constexpr U64 FILE_A_MASK = 0x0101010101010101ULL;
        static constexpr U64 RANK_1_MASK = 0x00000000000000FFULL;

        static constexpr Bitboard
        empty() noexcept {
            return Bitboard{0};
        }
        static constexpr Bitboard
        full() noexcept {
            return Bitboard{~static_cast<U64>(0)};
        }

        constexpr Bitboard() noexcept = default;
        explicit constexpr Bitboard(const U64 v) noexcept : m_{v} {
        }
        explicit constexpr Bitboard(const Square s) noexcept : m_{static_cast<U64>(1) << idx(s)} {
        }
        explicit constexpr Bitboard(const Rank r) noexcept : m_{RANK_1_MASK << (8 * idx(r))} {
        }
        explicit constexpr Bitboard(const File f) noexcept : m_{FILE_A_MASK << idx(f)} {
        }

        static constexpr Bitboard
        corners() noexcept {
            return Bitboard{A1} | Bitboard{A8} | Bitboard{H1} | Bitboard{H8};
        }
        static constexpr Bitboard
        sides() noexcept {
            return Bitboard{FILE_A} | Bitboard{FILE_H} | Bitboard{RANK_1} | Bitboard{RANK_8};
        }

        [[nodiscard]] constexpr U64
        value() const noexcept {
            return m_;
        }

        [[nodiscard]] constexpr Bitboard
        operator~() const noexcept {
            return Bitboard{~m_};
        }
        [[nodiscard]] constexpr Bitboard
        operator|(const Bitboard o) const noexcept {
            return Bitboard{m_ | o.m_};
        }
        [[nodiscard]] constexpr Bitboard
        operator&(const Bitboard o) const noexcept {
            return Bitboard{m_ & o.m_};
        }
        [[nodiscard]] constexpr Bitboard
        operator^(const Bitboard o) const noexcept {
            return Bitboard{m_ ^ o.m_};
        }

        constexpr Bitboard&
        operator|=(const Bitboard o) noexcept {
            m_ |= o.m_;
            return *this;
        }
        constexpr Bitboard&
        operator&=(const Bitboard o) noexcept {
            m_ &= o.m_;
            return *this;
        }
        constexpr Bitboard&
        operator^=(const Bitboard o) noexcept {
            m_ ^= o.m_;
            return *this;
        }

        [[nodiscard]] constexpr Bitboard
        operator<<(const int s) const noexcept {
            return Bitboard{m_ << s};
        }
        [[nodiscard]] constexpr Bitboard
        operator>>(const int s) const noexcept {
            return Bitboard{m_ >> s};
        }

        [[nodiscard]] constexpr bool
        operator==(const Bitboard o) const noexcept {
            return m_ == o.m_;
        }
        [[nodiscard]] constexpr bool
        operator!=(const Bitboard o) const noexcept {
            return m_ != o.m_;
        }
        [[nodiscard]] constexpr bool
        any() const noexcept {
            return m_ != 0;
        }
        [[nodiscard]] constexpr bool
        is_empty() const noexcept {
            return m_ == 0;
        }

        [[nodiscard]] constexpr bool
        is_set(const int bit) const noexcept {
            return (m_ >> bit) & 1ULL;
        }
        constexpr Bitboard&
        set(const int bit) noexcept {
            m_ |= (1ULL << bit);
            return *this;
        }
        constexpr Bitboard&
        unset(const int bit) noexcept {
            m_ &= ~(1ULL << bit);
            return *this;
        }
        constexpr Bitboard&
        flip(const int bit) noexcept {
            m_ ^= (1ULL << bit);
            return *this;
        }
        [[nodiscard]] constexpr bool
        is_set(const Square sq) const noexcept {
            return is_set(static_cast<int>(idx(sq)));
        }
        constexpr Bitboard&
        set(const Square sq) noexcept {
            return set(static_cast<int>(idx(sq)));
        }
        constexpr Bitboard&
        unset(const Square sq) noexcept {
            return unset(static_cast<int>(idx(sq)));
        }
        constexpr Bitboard&
        flip(const Square sq) noexcept {
            return flip(static_cast<int>(idx(sq)));
        }

        [[nodiscard]] constexpr int
        popcount() const noexcept {
            return bit::popcount(m_);
        }
        [[nodiscard]] constexpr int
        get_lsb() const noexcept {
            return bit::get_lsb(m_);
        }
        [[nodiscard]] constexpr int
        pop_lsb() noexcept {
            return bit::pop_lsb(m_);
        }
        [[nodiscard]] constexpr int
        get_msb() const noexcept {
            return bit::get_msb(m_);
        }

        template <typename F>
        void
        for_each_square(F&& f) const {
            Bitboard bb{m_};
            while (bb.any()) {
                f(to_enum<Square>(bb.pop_lsb()));
            }
        }

        class iterator {
          public:
            using value_type        = Square;
            using difference_type   = std::ptrdiff_t;
            using pointer           = Square*;
            using reference         = Square&;
            using iterator_category = std::input_iterator_tag;

            constexpr iterator() noexcept : bits_(0), current_(-1) {
            }
            explicit constexpr iterator(const U64 bits) noexcept : bits_(bits) {
                advance();
            }

            constexpr Square
            operator*() const noexcept {
                return to_enum<Square>(current_);
            }
            constexpr iterator&
            operator++() noexcept {
                advance();
                return *this;
            }
            constexpr iterator
            operator++(int) noexcept {
                const iterator tmp = *this;
                ++(*this);
                return tmp;
            }

            constexpr bool
            operator==(const iterator& o) const noexcept {
                return bits_ == o.bits_ && current_ == o.current_;
            }
            constexpr bool
            operator!=(const iterator& o) const noexcept {
                return !(*this == o);
            }

          private:
            U64 bits_;
            int current_{};

            void constexpr advance() noexcept {
                if (bits_ == 0) {
                    current_ = -1;
                    return;
                }
                current_ = bit::pop_lsb(bits_);
            }
        };

        [[nodiscard]] constexpr iterator
        begin() const noexcept {
            return iterator{m_};
        }
        static constexpr iterator
        end() noexcept {
            return iterator{};
        }

        [[nodiscard]] std::string
        to_string() const {
            static constexpr char empty_board[] = "  A B C D E F G H   \n"
                                                  "8 . . . . . . . . 8 \n"
                                                  "7 . . . . . . . . 7 \n"
                                                  "6 . . . . . . . . 6 \n"
                                                  "5 . . . . . . . . 5 \n"
                                                  "4 . . . . . . . . 4 \n"
                                                  "3 . . . . . . . . 3 \n"
                                                  "2 . . . . . . . . 2 \n"
                                                  "1 . . . . . . . . 1 \n"
                                                  "  A B C D E F G H   \n";

            static constexpr auto row_len = std::distance(empty_board, ranges::find(empty_board, '8'));
            static constexpr auto col_len = std::distance(empty_board, ranges::find(empty_board, 'A'));

            std::string out(empty_board);

            for (const Square sq : *this) {
                const auto i = row_len + static_cast<Isize>(idx(flip_rank(rank_of(sq)))) * row_len +
                               col_len * static_cast<Isize>(idx(file_of(sq)) + 1);
                assert(i >= 0);
                out[static_cast<std::size_t>(i)] = 'X';
            }

            return out;
        }

      private:
        U64 m_{0};
    };

    using bb = Bitboard;
} // namespace chepp

template <>
struct std::hash<chepp::Bitboard> {
    std::size_t
    operator()(const chepp::Bitboard& m) const noexcept {
        return std::hash<std::uint64_t>()(m.value());
    }
};

namespace chepp {
    namespace detail {
        // squares that do not wrap around the board when shifted in `dir`
        template <Direction dir>
            requires(dir != NO_DIRECTION)
        constexpr Bitboard
        shift_mask() {
            if constexpr (dir == EAST || dir == NORTH_EAST || dir == SOUTH_EAST) {
                return ~Bitboard(FILE_H);
            } else if constexpr (dir == WEST || dir == NORTH_WEST || dir == SOUTH_WEST) {
                return ~Bitboard(FILE_A);
            } else {
                return bb::full();
            }
        }
    } // namespace detail

    // Shifts by each direction in turn, dropping squares that leave the board.
    template <Direction... Dirs>
    constexpr Bitboard
    shift(Bitboard b) {
        if constexpr (sizeof...(Dirs) == 1) {
            constexpr int      step = offset(std::get<0>(std::tuple{Dirs...}));
            constexpr Bitboard mask = detail::shift_mask<std::get<0>(std::tuple{Dirs...})>();
            return step > 0 ? (b & mask) << step : (b & mask) >> -step;
        } else {
            ((b = shift<Dirs>(b)), ...);
            return b;
        }
    }
} // namespace chepp

#endif
