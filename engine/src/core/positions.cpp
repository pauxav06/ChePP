#include "positions.h"

#include "movegen.h"
#include "uci_notation.h"

namespace chepp {

template <bool validate>
Result<void>
Positions::set_pos(const Position& pos, const tcb::span<const Move> moves) {
    clear();

    m_positions.reserve(moves.size() + MAX_PLY + 1);
    m_hashes.reserve(MAX_PLY + 1);

    m_positions.emplace_back(pos);
    m_hashes.push_back(HashEntry{pos.hash(), 1, NO_PREVIOUS});

    for (std::size_t i = 0; i < moves.size(); ++i) {
        const Move m = moves[i];

        if constexpr (validate) {
            if (!is_legal_move(m_positions.back(), m)) {
                return fail(Errc::IllegalMove, fmt::format("moves[{}] = {}", i, uci::text(m)));
            }
        }

        do_move(m);
    }

    m_start_size = m_positions.size();
    return {};
}

template <bool validate>
Result<void>
Positions::set_fen(const std::string& fen_string, const tcb::span<const Move> moves) {
    const auto pos = uci::parse<Fen>(fen_string).and_then(&Position::from_fen);
    if (!pos.has_value()) {
        return tl::unexpected(pos.error());
    }
    return set_pos<validate>(*pos, moves);
}

template Result<void> Positions::set_pos<false>(const Position&, tcb::span<const Move>);
template Result<void> Positions::set_pos<true>(const Position&, tcb::span<const Move>);
template Result<void> Positions::set_fen<false>(const std::string&, tcb::span<const Move>);
template Result<void> Positions::set_fen<true>(const std::string&, tcb::span<const Move>);

} // namespace chepp
