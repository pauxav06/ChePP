#ifndef CHEPP_ATTACKS_H
#define CHEPP_ATTACKS_H

// Attack lookups used during search: precomputed tables plus magic bitboards for sliders.
// Requires attacks::init().

#include "bitboard.h"
#include "magics.h"
#include "rays.h"

#include <array>

namespace chepp::attacks {

namespace detail {
    inline rays::SquareTable LINES{};
    inline rays::SquareTable SEGMENTS{};

    inline constexpr std::array<std::array<Bitboard, N_SQUARES>, N_COLORS> PAWN = [] {
        std::array<std::array<Bitboard, N_SQUARES>, N_COLORS> res{};
        for (const Color c : COLORS) {
            for (const Square sq : SQUARES) res[idx(c)][idx(sq)] = rays::pawn_attacks(c, sq);
        }
        return res;
    }();

    inline constexpr std::array<std::array<Bitboard, N_SQUARES>, N_PIECE_TYPES> EMPTY_BOARD = [] {
        std::array<std::array<Bitboard, N_SQUARES>, N_PIECE_TYPES> res{};
        for (const PieceType pt : PIECE_TYPES) {
            for (const Square sq : SQUARES) res[idx(pt)][idx(sq)] = rays::empty_board_attacks(pt, sq);
        }
        return res;
    }();

    template <PieceType pt>
    using Magics = magics::MagicTable<pt, std::conditional_t<USE_PEXT, magics::PEXTIndexer, magics::ShiftIndexer>>;

    // defined and loaded in attacks.cpp
    extern Magics<ROOK>   ROOK_MAGICS;
    extern Magics<BISHOP> BISHOP_MAGICS;
    extern bool           INITIALIZED;

    [[nodiscard]] inline Bitboard
    rook(const Square sq, const Bitboard occupancy) noexcept {
        DASSERT(INITIALIZED);
        return ROOK_MAGICS.attack(sq, occupancy);
    }

    [[nodiscard]] inline Bitboard
    bishop(const Square sq, const Bitboard occupancy) noexcept {
        DASSERT(INITIALIZED);
        return BISHOP_MAGICS.attack(sq, occupancy);
    }
} // namespace detail

// Loads the generated line and magic tables. Call once at startup, before any other function here.
void init() noexcept;

// The full rank, file or diagonal through both squares, or empty if they are not aligned.
[[nodiscard]] inline Bitboard
line(const Square a, const Square b) noexcept {
    return detail::LINES[idx(a)][idx(b)];
}

// Squares from `a` to `b` inclusive, or empty if they are not aligned.
[[nodiscard]] inline Bitboard
segment(const Square a, const Square b) noexcept {
    return detail::SEGMENTS[idx(a)][idx(b)];
}

// Squares strictly between `a` and `b`.
[[nodiscard]] inline Bitboard
between(const Square a, const Square b) noexcept {
    return segment(a, b).unset(a).unset(b);
}

[[nodiscard]] inline bool
aligned(const Square a, const Square b, const Square c) noexcept {
    return line(a, b) == line(b, c);
}

// Attacks of a piece on an empty board. `c` only matters for pawns.
template <PieceType pt>
    requires(pt != NO_PIECE_TYPE)
[[nodiscard]] constexpr Bitboard
pseudo(const Square sq, const Color c = WHITE) noexcept {
    if constexpr (pt == PAWN) {
        return detail::PAWN[idx(c)][idx(sq)];
    } else {
        return detail::EMPTY_BOARD[idx(pt)][idx(sq)];
    }
}

// Attacks of a piece given the board occupancy. `c` only matters for pawns.
template <PieceType pt>
    requires(pt != NO_PIECE_TYPE)
[[nodiscard]] inline Bitboard
of(const Square sq, const Bitboard occupancy = bb::empty(), const Color c = WHITE) noexcept {
    if constexpr (pt == BISHOP) {
        return detail::bishop(sq, occupancy);
    } else if constexpr (pt == ROOK) {
        return detail::rook(sq, occupancy);
    } else if constexpr (pt == QUEEN) {
        return detail::bishop(sq, occupancy) | detail::rook(sq, occupancy);
    } else {
        return pseudo<pt>(sq, c);
    }
}

} // namespace chepp::attacks

#endif // CHEPP_ATTACKS_H
