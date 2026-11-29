#include "see.h"

#include "attacks.h"


namespace chepp {

int
see(const Position& pos, const Move move) {
    assert(move.type_of() != CASTLING);

    const Square from      = move.from_sq();
    const Square to        = move.to_sq();
    const Piece  moving_pc = pos.piece_at(from);

    assert(moving_pc != NO_PIECE);

    const Color     us    = color_of(moving_pc);
    const Color     them  = ~us;
    const Direction up    = (us == WHITE) ? NORTH : SOUTH;
    const bool      is_ep = move.type_of() == EN_PASSANT;

    ArrayList<int, 33> gains; // at most one entry per piece, plus the first capture

    Bitboard occ = pos.occupancy();
    occ.unset(is_ep ? to - up : to);

    auto attackers = pos.attacking_sq(to, occ);

    if (attackers.is_set(pos.ksq(WHITE)) && attackers.is_set(pos.ksq(BLACK))) {
        attackers.unset(pos.ksq(WHITE));
        attackers.unset(pos.ksq(BLACK));
    }

    auto capture = [&](const Square sq) {
        occ &= ~Bitboard(sq);
        attackers |= (attacks::of<ROOK>(to, occ) & pos.occupancy(ROOK, QUEEN));
        attackers |= (attacks::of<BISHOP>(to, occ) & pos.occupancy(BISHOP, QUEEN));
        attackers &= occ;
    };

    const Piece captured = pos.piece_at(is_ep ? to - up : to);

    capture(from);
    gains.push_back(captured != NO_PIECE ? piece_value(captured) : 0);
    int balance = captured != NO_PIECE ? piece_value(captured) : 0;

    Color     side             = them;
    PieceType cur              = pos.piece_type_at(from);
    bool      king_can_capture = false;

    while (true) {
        const Bitboard attacking = attackers & pos.occupancy(side);
        king_can_capture         = (attackers & pos.occupancy(~side)) == Bitboard::empty();

        if (attacking == bb::empty()) break;

        Square    chosen_sq = NO_SQUARE;
        PieceType chosen_pt = NO_PIECE_TYPE;

        for (const PieceType pt : PIECE_TYPES) {
            if (const auto att{pos.occupancy(side, pt) & attacking}; att != bb::empty()) {
                chosen_pt = pt;
                chosen_sq = to_enum<Square>(att.get_lsb());
                break;
            }
        }
        if (chosen_pt == KING && !king_can_capture) {
            break;
        }

        capture(chosen_sq);
        side = ~side;

        balance = -balance + piece_value(cur);
        gains.push_back(balance);

        cur = chosen_pt;
    }

    for (size_t i = gains.size() - 1; i > 0; --i) {
        gains[i - 1] = std::min(-gains[i], gains[i - 1]);
    }

    return gains.empty() ? 0 : gains[0];
}

} // namespace chepp
