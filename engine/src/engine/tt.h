#ifndef TT_H
#define TT_H

#include "core.h"
#include "format.h"

#include <bit>
#include <memory>
#include <new>
#include <optional>
#include <vector>


namespace chepp {
    // Clusters of five 12-byte entries, one cache line each. An entry is identified by the low 32
    // bits of the hash; the cluster index comes from the high bits of hash * cluster count.
    struct TT {
        enum class Bound : uint8_t {
            EXACT,
            LOWER,
            UPPER,
        };
        using enum Bound;

        struct Entry {
            int     depth{0};
            int16_t score{0};
            Move    move{Move::none()};
            Bound   bound{Bound::EXACT};
            int16_t static_eval{0};
        };

        // Allocates (and clears) the table. Keeps the previous table if the memory is not available.
        [[nodiscard]] Result<void>
        resize(const size_t mb) {
            const size_t n     = std::max<size_t>(1, mb * 1024 * 1024 / sizeof(Cluster));
            Cluster*     table = new (std::nothrow) Cluster[n];
            if (table == nullptr) {
                return fail(Errc::OptionFailed, fmt::format("cannot allocate {} MB for the hash table", mb));
            }
            m_clusters.reset(table);
            m_size       = n;
            m_generation = 0;
            return {};
        }

        void
        reset() {
            m_generation = 0;
            std::fill_n(m_clusters.get(), m_size, Cluster{});
        }

        void
        prefetch(const zobrist::Hash hash) const noexcept {
            utils::prefetch(&cluster(hash));
        }

        [[nodiscard]] std::optional<Entry>
        probe(const zobrist::Hash hash) const {
            const uint32_t key = key_of(hash);
            for (const Slot& slot : cluster(hash).slots) {
                if (slot.key == key && slot.depth != 0) {
                    return Entry{slot.depth - 1, slot.score, slot.move, slot.bound(), slot.static_eval};
                }
            }
            return std::nullopt;
        }

        void
        store(const zobrist::Hash hash,
              const uint16_t      depth,
              const int16_t       score,
              Bound               bound,
              const Move          move,
              int16_t             static_eval) {
            const uint32_t key     = key_of(hash);
            const auto     stored  = static_cast<uint8_t>(std::min<int>(depth, 254) + 1);
            Cluster&       c       = cluster(hash);
            Slot*          target  = &c.slots[0];
            bool           matched = false;
            for (Slot& slot : c.slots) {
                if (slot.key == key && slot.depth != 0) {
                    target  = &slot;
                    matched = true;
                    break;
                }
                if (slot.depth == 0) {
                    target = &slot;
                    break;
                }
                if (worth(slot) < worth(*target)) {
                    target = &slot;
                }
            }

            if (matched) {
                // a shallower search of the same position from this search keeps the deeper result
                const bool replace =
                    bound == EXACT || target->generation() != m_generation || stored + 4 > target->depth;
                if (!replace) {
                    if (move != Move::none()) target->move = move;
                    return;
                }
                // a search without a best move keeps the previous one
                const Move kept = move == Move::none() ? target->move : move;
                *target         = Slot{key, kept, score, static_eval, stored, pack(m_generation, bound)};
                return;
            }
            *target = Slot{key, move, score, static_eval, stored, pack(m_generation, bound)};
        }

        void
        new_generation() {
            m_generation = static_cast<uint8_t>((m_generation + 1) & GENERATION_MASK);
        }

        // permille of the first 1000 clusters' entries written in this search
        [[nodiscard]] int
        hashfull() const {
            int        used = 0;
            const auto n    = std::min<size_t>(1000, m_size);
            for (size_t i = 0; i < n; ++i) {
                for (const Slot& slot : m_clusters[i].slots) {
                    used += as_int(slot.depth != 0 && slot.generation() == m_generation);
                }
            }
            return static_cast<int>(used * 1000 / (n * CLUSTER_SIZE));
        }

        // mate and tablebase scores count plies from the node; the table stores them from the root
        static int
        store_score(const int score, const int ply) {
            if (score >= WIN_TB - MAX_PLY) return score + ply;
            if (score <= LOSS_TB + MAX_PLY) return score - ply;
            return score;
        }

        static int
        read_score(const int score, const int ply) {
            if (score >= WIN_TB - MAX_PLY) return score - ply;
            if (score <= LOSS_TB + MAX_PLY) return score + ply;
            return score;
        }

      private:
        static constexpr int     CLUSTER_SIZE    = 5;
        static constexpr uint8_t GENERATION_MASK = 0x3F;

        struct Slot {
            uint32_t key{0};
            Move     move{Move::none()};
            int16_t  score{0};
            int16_t  static_eval{0};
            uint8_t  depth{0}; // depth + 1, 0 marks an empty slot
            uint8_t  gen_bound{0};

            [[nodiscard]] Bound
            bound() const {
                return static_cast<Bound>(gen_bound & 0x3);
            }
            [[nodiscard]] uint8_t
            generation() const {
                return static_cast<uint8_t>(gen_bound >> 2);
            }
        };
        static_assert(sizeof(Slot) == 12);

        struct alignas(64) Cluster {
            std::array<Slot, CLUSTER_SIZE> slots{};
        };
        static_assert(sizeof(Cluster) == 64);

        [[nodiscard]] static uint8_t
        pack(const uint8_t generation, const Bound bound) {
            return static_cast<uint8_t>((generation << 2) | static_cast<uint8_t>(bound));
        }

        [[nodiscard]] static uint32_t
        key_of(const zobrist::Hash hash) {
            return static_cast<uint32_t>(hash);
        }

        // the slot with the lowest worth is replaced: shallow entries from old searches first
        [[nodiscard]] int
        worth(const Slot& slot) const {
            const int age = (m_generation - slot.generation()) & GENERATION_MASK;
            return slot.depth - 8 * age;
        }

        [[nodiscard]] const Cluster&
        cluster(const zobrist::Hash hash) const {
            return m_clusters[utils::mul_hi64(hash, m_size)];
        }
        [[nodiscard]] Cluster&
        cluster(const zobrist::Hash hash) {
            return m_clusters[utils::mul_hi64(hash, m_size)];
        }

        uint8_t              m_generation{0};
        std::unique_ptr<Cluster[]> m_clusters{};
        size_t                     m_size{0};
    };
} // namespace chepp

#endif // TT_H
