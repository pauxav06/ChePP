#ifndef ZOBRIST_H
#define ZOBRIST_H

#include "types.h"

#include <cstdint>
#include <functional>

struct ConstexprPRNG {
    using result_type = std::uint64_t;

    std::uint64_t state;

    constexpr explicit ConstexprPRNG(std::uint64_t seed) : state(seed) {
    }

    constexpr std::uint64_t
    next() {
        std::uint64_t z = (state += 0x9E3779B97f4A7C15ull);
        z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z               = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    constexpr std::uint64_t
    next(std::uint64_t max) {
        return next() % max;
    }
};

namespace chepp::zobrist {
    using Hash = uint64_t;

    // Filled in row-major order from one PRNG stream per table.
    inline constexpr auto PSQ = [] {
        ConstexprPRNG                                           rng{0x1234};
        std::array<std::array<Hash, N_SQUARES>, N_PIECES> res{};
        for (auto& row : res) {
            for (auto& h : row) h = rng.next();
        }
        return res;
    }();

    template <std::size_t N>
    constexpr std::array<Hash, N>
    random_hashes(const std::uint64_t seed) {
        ConstexprPRNG        rng{seed};
        std::array<Hash, N> res{};
        for (auto& h : res) h = rng.next();
        return res;
    }

    inline constexpr auto EP       = random_hashes<N_FILES>(0x432);
    inline constexpr auto CASTLING = random_hashes<N_CASTLING_TYPES>(0x888);
    inline constexpr auto SIDE     = random_hashes<N_COLORS>(0x111111);

    inline constexpr void
    flip_piece(Hash& hash, const Piece pt, const Square sq) {
        hash ^= PSQ[idx(pt)][idx(sq)];
    }

    inline constexpr void
    move_piece(Hash& hash, const Piece pt, const Square from, const Square to) {
        flip_piece(hash, pt, from);
        flip_piece(hash, pt, to);
    }

    inline constexpr void
    promote_piece(Hash& hash, const Color c, const PieceType pt, const Square sq) {
        flip_piece(hash, make_piece(c, PAWN), sq);
        flip_piece(hash, make_piece(c, pt), sq);
    }

    inline constexpr void
    flip_castling_rights(Hash& hash, const uint8_t mask) {
        for (const CastlingType type : CASTLING_TYPES) {
            if ((mask & castling_mask(type)) != 0) hash ^= CASTLING[idx(type)];
        }
    }

    inline constexpr void
    flip_ep(Hash& hash, const File fl) {
        hash ^= EP[idx(fl)];
    }

    inline constexpr void
    flip_color(Hash& hash) {
        hash ^= SIDE[idx(WHITE)];
    }

} // namespace chepp::zobrist

#endif // ZOBRIST_H
