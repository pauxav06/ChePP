#ifndef CHEPP_RAYS_H
#define CHEPP_RAYS_H

// Constexpr board geometry: sliding rays, lines and segments between squares.
// Slow; used to build lookup tables, not during search.

#include "bitboard.h"

#include <array>

namespace chepp::rays {

using SquareTable = std::array<std::array<Bitboard, N_SQUARES>, N_SQUARES>;

// Squares reached from `sq` in each direction, stopping at (and including) the first blocker.
template <Direction... Dirs>
constexpr Bitboard
ray(const Square sq, const Bitboard blockers = bb::empty()) {
    if constexpr (sizeof...(Dirs) == 1) {
        Bitboard attacks = bb::empty();
        Bitboard b       = shift<Dirs...>(Bitboard(sq));
        while (b != bb::empty()) {
            attacks |= b;
            if ((b & blockers) != bb::empty()) break;
            b = shift<Dirs...>(b);
        }
        return attacks;
    } else {
        return (ray<Dirs>(sq, blockers) | ...);
    }
}

constexpr Bitboard
orthogonal(const Square sq, const Bitboard blockers = bb::empty()) {
    return ray<NORTH, EAST, SOUTH, WEST>(sq, blockers);
}

constexpr Bitboard
diagonal(const Square sq, const Bitboard blockers = bb::empty()) {
    return ray<NORTH_EAST, SOUTH_EAST, NORTH_WEST, SOUTH_WEST>(sq, blockers);
}

template <PieceType pt>
    requires(pt == BISHOP || pt == ROOK || pt == QUEEN)
constexpr Bitboard
slider(const Square sq, const Bitboard blockers = bb::empty()) {
    if constexpr (pt == BISHOP) {
        return diagonal(sq, blockers);
    } else if constexpr (pt == ROOK) {
        return orthogonal(sq, blockers);
    } else {
        return diagonal(sq, blockers) | orthogonal(sq, blockers);
    }
}

// Squares whose occupancy changes the slider's attacks (board edges never block).
template <PieceType pt>
    requires(pt == BISHOP || pt == ROOK)
constexpr Bitboard
relevancy_mask(const Square sq) {
    Bitboard mask = ~bb::sides();
    if constexpr (pt == ROOK) {
        if (rank_of(sq) == RANK_1 || rank_of(sq) == RANK_8) mask |= Bitboard(rank_of(sq));
        if (file_of(sq) == FILE_A || file_of(sq) == FILE_H) mask |= Bitboard(file_of(sq));
        mask &= ~bb::corners();
    }
    return slider<pt>(sq) & mask;
}

// The full rank, file or diagonal through both squares, or empty if they are not aligned.
constexpr Bitboard
line(const Square sq1, const Square sq2) {
    const auto f1 = static_cast<int>(idx(file_of(sq1))), r1 = static_cast<int>(idx(rank_of(sq1)));
    const auto f2 = static_cast<int>(idx(file_of(sq2))), r2 = static_cast<int>(idx(rank_of(sq2)));
    if (f1 == f2) return Bitboard{file_of(sq1)};
    if (r1 == r2) return Bitboard{rank_of(sq1)};
    if (f1 - r1 == f2 - r2 || f1 + r1 == f2 + r2) {
        return (diagonal(sq1) & diagonal(sq2)).set(sq1).set(sq2);
    }
    return bb::empty();
}

// Squares from `from` to `to` inclusive, or empty if they are not aligned.
constexpr Bitboard
segment(const Square from, const Square to) {
    if (orthogonal(from).is_set(to)) {
        return (orthogonal(from, Bitboard(to)) & orthogonal(to, Bitboard(from))).set(from).set(to);
    }
    if (diagonal(from).is_set(to)) {
        return (diagonal(from, Bitboard(to)) & diagonal(to, Bitboard(from))).set(from).set(to);
    }
    return bb::empty();
}

constexpr Bitboard
pawn_attacks(const Color c, const Square sq) {
    const Bitboard b{sq};
    return c == WHITE ? shift<NORTH_WEST>(b) | shift<NORTH_EAST>(b) : shift<SOUTH_WEST>(b) | shift<SOUTH_EAST>(b);
}

// Attacks on an empty board (pawns excluded: they depend on the color).
constexpr Bitboard
empty_board_attacks(const PieceType pt, const Square sq) {
    const Bitboard b{sq};
    switch (pt) {
        case KNIGHT:
            return shift<NORTH, NORTH, EAST>(b) | shift<NORTH, NORTH, WEST>(b) | shift<SOUTH, SOUTH, EAST>(b) |
                   shift<SOUTH, SOUTH, WEST>(b) | shift<EAST, EAST, NORTH>(b) | shift<EAST, EAST, SOUTH>(b) |
                   shift<WEST, WEST, NORTH>(b) | shift<WEST, WEST, SOUTH>(b);
        case BISHOP: return diagonal(sq);
        case ROOK: return orthogonal(sq);
        case QUEEN: return diagonal(sq) | orthogonal(sq);
        case KING:
            return shift<NORTH>(b) | shift<SOUTH>(b) | shift<EAST>(b) | shift<WEST>(b) | shift<NORTH, EAST>(b) |
                   shift<NORTH, WEST>(b) | shift<SOUTH, EAST>(b) | shift<SOUTH, WEST>(b);
        default: return bb::empty();
    }
}

} // namespace chepp::rays

#endif // CHEPP_RAYS_H
