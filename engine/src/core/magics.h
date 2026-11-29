#ifndef CHEPP_MAGICS_H
#define CHEPP_MAGICS_H

// Magic bitboard tables for sliders. Built by dump_magics, loaded by attacks.cpp.

#include "bitboard.h"
#include "rays.h"
#include "utils.h"

#include <array>
#include <random>
#include <vector>

namespace chepp::magics {

    template <PieceType pc>
    constexpr std::size_t
    magics_size() {
        size_t ret = 0;
        for (const Square sq : SQUARES) {
            ret += 1ULL << rays::relevancy_mask<pc>(sq).popcount();
        }
        return ret;
    }

    template <PieceType pc, typename Indexer>
        requires(std::is_aggregate_v<Indexer>)
    struct MagicTable {
        using indexer_t  = Indexer;
        using index_type = Indexer::index_type;
        using mask_type  = Bitboard::U64;

        static constexpr size_t size = magics_size<pc>();

        std::array<Indexer, N_SQUARES>    m_indexers{};
        std::array<index_type, N_SQUARES> m_offsets{};
        std::array<mask_type, size>       m_attacks{};

        template <typename OutIt>
        OutIt write(OutIt out) const {
            ranges::for_each(m_indexers, [&](const auto& indexer) { out = indexer.write(out); });
            ranges::for_each(m_offsets, [&](const auto& off) { out = utils::write(off, out); });
            ranges::for_each(m_attacks, [&](const auto& atk) { out = utils::write(atk, out); });
            return out;
        }
        template <typename InIt>
        InIt read(InIt in) {
            ranges::for_each(m_indexers, [&](auto& indexer) { in = indexer.read(in); });
            ranges::for_each(m_offsets, [&](auto& off) { in = utils::read(off, in); });
            ranges::for_each(m_attacks, [&](auto& atk) { in = utils::read(atk, in); });
            return in;
        }

        void
        init() {
            size_t offset = 0;

            for (const Square sq : SQUARES) {
                const auto        mask = rays::relevancy_mask<pc>(sq);
                const std::size_t combinations{size_t{1} << mask.popcount()};

                std::vector<mask_type> blockers_vec;
                blockers_vec.reserve(combinations);
                for (std::size_t comb{size_t{0}}; comb < combinations; ++comb) {
                    Bitboard    blockers{0};
                    std::size_t bit{0};
                    for (const Square s : mask) {
                        if ((comb & (size_t{1} << bit++)) != 0) {
                            blockers.set(s);
                        }
                    }
                    blockers_vec.push_back(blockers.value());
                }

                m_indexers[idx(sq)] = Indexer::make(mask.value(), blockers_vec);
                m_offsets[idx(sq)]  = static_cast<index_type>(offset);
                for (auto& i : blockers_vec) {
                    m_attacks[offset + m_indexers[idx(sq)].index(i)] = rays::slider<pc>(sq, Bitboard{i}).value();
                }

                offset += combinations;
            }
        }

        [[nodiscard]] HEDLEY_ALWAYS_INLINE Bitboard
        attack(Square sq, Bitboard occupancy) const noexcept {
            return Bitboard{m_attacks[m_offsets[idx(sq)] + m_indexers[idx(sq)].index(occupancy.value())]};
        }
    };

    struct ShiftIndexer {
        using index_type = uint32_t;
        using mask_type  = Bitboard::U64;
        using magic_type = uint64_t;
        using shift_type = int32_t;

        mask_type  m_mask{};
        shift_type m_shift{};
        magic_type m_magic{};

        template <typename OutIt>
        OutIt write(OutIt out) const {
            out = utils::write(m_mask, out);
            out = utils::write(m_shift, out);
            out = utils::write(m_magic, out);
            return out;
        }

        template <typename InIt>
        InIt read(InIt in) {
            in = utils::read(m_mask, in);
            in = utils::read(m_shift, in);
            in = utils::read(m_magic, in);
            return in;
        }

        static ShiftIndexer
        make(const mask_type mask, const std::vector<mask_type>& blockers) {
            return ShiftIndexer{mask, 64 - bit::popcount(mask), find_magic(mask, blockers)};
        }

        [[nodiscard]] constexpr HEDLEY_ALWAYS_INLINE index_type
        index(const mask_type blockers) const {
            return static_cast<index_type>(((blockers & m_mask) * m_magic) >> m_shift);
        }

        static magic_type
        find_magic(const mask_type mask, const std::vector<mask_type>& blockers) {
            constexpr uint64_t MAX_TRIES = 1'000'000;

            for (uint64_t tries = 0; tries < MAX_TRIES; ++tries) {
                const magic_type candidate = random_magic();
                bool             fail      = false;
                std::vector      used(1ULL << bit::popcount(mask), false);

                for (const auto& blocker : blockers) {
                    const auto idx =
                        static_cast<index_type>(((blocker & mask) * candidate) >> (64 - bit::popcount(mask)));
                    if (used.at(idx)) {
                        fail = true;
                        break;
                    }
                    used.at(idx) = true;
                }

                if (!fail) return candidate;
            }

            fmt::println(stderr, "Failed to find magic number for slider movegen");
            std::abort();
        }

        static magic_type
        random_magic() {
            // fixed seed: the same tables on every build
            static std::mt19937_64                         gen(0xC4E99ULL);
            static std::uniform_int_distribution<uint64_t> dist{};
            return dist(gen) & dist(gen) & dist(gen);
        }
    };

    struct PEXTIndexer {
        using index_type = uint32_t;
        using mask_type  = Bitboard::U64;

        mask_type m_mask{};

        template <typename OutIt>
        OutIt write(OutIt out) const {
            return utils::write(m_mask, out);
        }

        template <typename InIt>
        InIt read(InIt in) {
            return utils::read(m_mask, in);
        }

        static constexpr PEXTIndexer
        make(const mask_type mask, const std::vector<mask_type>&) {
            return PEXTIndexer{mask};
        }

        [[nodiscard]] HEDLEY_ALWAYS_INLINE index_type
        index(mask_type blockers) const {
            return static_cast<index_type>(pext(blockers, m_mask));
        }
    };

} // namespace chepp::magics

#endif // CHEPP_MAGICS_H
