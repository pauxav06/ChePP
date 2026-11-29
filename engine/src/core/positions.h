#ifndef CHEPP_POSITIONS_H
#define CHEPP_POSITIONS_H

#include "error.h"
#include "position.h"
#include "ranges.h"
#include "span.h"
#include "types.h"

#include <string>
#include <utility>
#include <vector>

namespace chepp {

// Game history: the positions from the root to the current one, with repetition counts.
class Positions {
  public:
    using Ref      = Position&;
    using ConstRef = const Position&;
    using Handle   = RandomAccessHandle<std::vector<Position>>;

    void
    clear() {
        m_positions.clear();
        m_hashes.clear();
        m_start_size = 0;
    }

    // Replaces the history with `pos` followed by `moves`.
    // With `validate`, rejects a move that is not legal in its position.
    template <bool validate = false>
    Result<void> set_pos(const Position& pos, tcb::span<const Move> moves = {});

    template <bool validate = false>
    Result<void> set_fen(const std::string& fen_string, tcb::span<const Move> moves = {});

    [[nodiscard]] uint32_t
    ply() const {
        return static_cast<uint32_t>(m_positions.size() - m_start_size);
    }

    tcb::span<Position>
    positions() {
        return {m_positions.data() + m_start_size - 1, m_positions.size() - m_start_size + 1};
    }
    [[nodiscard]] tcb::span<const Position>
    positions() const {
        return {m_positions.data() + m_start_size - 1, m_positions.size() - m_start_size + 1};
    }

    Ref
    operator[](const std::size_t ply) {
        return positions()[ply];
    }
    [[nodiscard]] ConstRef
    operator[](const std::size_t ply) const {
        return positions()[ply];
    }

    Ref
    operator()(const std::size_t ply) {
        return positions()[ply];
    }
    [[nodiscard]] ConstRef
    operator()(const std::size_t ply) const {
        return positions()[ply];
    }

    Ref
    last() {
        return positions()[ply()];
    }
    [[nodiscard]] ConstRef
    last() const {
        return positions()[ply()];
    }

    void
    do_move(const Move move) {
        assert(ply() < MAX_PLY);

        m_positions.push_back(m_positions.back());
        m_positions.back().do_move(move);

        // earlier occurrence of the same position since the last irreversible move
        const zobrist::Hash hash   = last().hash();
        const Usize         n      = m_hashes.size();
        const Usize         window = std::min<Usize>(last().halfmove_clock(), n);
        HashEntry           entry{hash, 1, NO_PREVIOUS};
        for (Usize back = 1; back <= window; ++back) {
            if (m_hashes[n - back].hash == hash) {
                entry.count    = m_hashes[n - back].count + 1;
                entry.previous = n - back;
                break;
            }
        }
        m_hashes.push_back(entry);
    }

    void
    undo_move() {
        assert(ply() > 0);

        m_hashes.pop_back();
        m_positions.pop_back();
    }

    // The current position is a draw by repetition: its third occurrence, or a repeat of a position
    // reached after the root (inside the search tree a twofold repetition is enough).
    [[nodiscard]] bool
    is_repetition() const {
        const HashEntry& e    = m_hashes.back();
        const Usize      root = m_start_size == 0 ? 0 : m_start_size - 1;
        return e.count >= 3 || (e.previous != NO_PREVIOUS && e.previous > root);
    }

    [[nodiscard]] bool
    is_50_move_rule() const {
        return m_positions.back().halfmove_clock() >= 100;
    }

    Handle
    handle_to_last() {
        return Handle{&m_positions, static_cast<unsigned>(m_positions.size() - 1)};
    }

  private:
    struct HashEntry {
        zobrist::Hash hash;
        int           count;    // occurrences of this position so far, this one included
        Usize         previous; // index of the previous occurrence
    };
    static constexpr Usize NO_PREVIOUS = ~Usize{0};

    std::vector<Position>  m_positions{};
    std::vector<HashEntry> m_hashes{};
    std::size_t            m_start_size{0};
};

} // namespace chepp

#endif // CHEPP_POSITIONS_H
