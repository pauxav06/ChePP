#include "position.h"

#include "attacks.h"

#include <algorithm>

namespace chepp {

namespace {

Result<void>
validate_placement(const Fen& fen) {
    auto count = [&](const Piece pc) {
        return std::count(fen.pieces.begin(), fen.pieces.end(), pc);
    };
    if (count(W_KING) != 1 || count(B_KING) != 1) {
        return fail(Errc::InvalidPosition, "each side needs exactly one king");
    }
    for (const File f : FILES) {
        for (const Rank r : {RANK_1, RANK_8}) {
            if (type_of(fen.pieces[idx(make_square(f, r))]) == PAWN) {
                return fail(Errc::InvalidPosition, "pawn on the first or last rank");
            }
        }
    }
    for (const CastlingType ct : CASTLING_TYPES) {
        if (!fen.crs.has(ct)) continue;
        const Color c = color_of(ct);
        if (fen.pieces[idx(king_move(ct).from)] != make_piece(c, KING) ||
            fen.pieces[idx(rook_move(ct).from)] != make_piece(c, ROOK)) {
            return fail(Errc::InvalidPosition, "castling rights without king and rook on their squares");
        }
    }
    if (fen.ep_square != NO_SQUARE) {
        const Color     us       = fen.color;
        const Direction up       = us == WHITE ? NORTH : SOUTH;
        const Rank      ep_rank  = us == WHITE ? RANK_6 : RANK_3;
        const Square    ep       = fen.ep_square;
        if (rank_of(ep) != ep_rank || fen.pieces[idx(ep)] != NO_PIECE || fen.pieces[idx(ep + up)] != NO_PIECE ||
            fen.pieces[idx(ep - up)] != make_piece(~us, PAWN)) {
            return fail(Errc::InvalidPosition, "en passant square without a pawn that just moved two squares");
        }
    }
    return {};
}

} // namespace

Result<Position>
Position::from_fen(const Fen& fen) {
    if (auto ok = validate_placement(fen); !ok) {
        return tl::unexpected{std::move(ok.error())};
    }

    Position pos{};
    pos.m_crs            = fen.crs;
    pos.m_color          = fen.color;
    pos.m_halfmove_clock = fen.halfmove;
    pos.m_fullmove_clock = fen.fullmove;
    pos.m_ep_square      = fen.ep_square;
    for (const Square sq : SQUARES) {
        if (fen.pieces[idx(sq)] != NO_PIECE) {
            pos.set_piece(fen.pieces[idx(sq)], sq);
        }
    }
    pos.update();

    if (pos.in_check(~pos.side_to_move())) {
        return fail(Errc::InvalidPosition, "the side not to move is in check");
    }
    const Color us = pos.side_to_move();
    if (pos.m_ep_square != NO_SQUARE && (attacks::pseudo<PAWN>(pos.m_ep_square, ~us) & pos.occupancy(us, PAWN)).is_empty()) {
        pos.m_ep_square = NO_SQUARE;
    }

    pos.m_hash = pos.compute_zobrist();
    return pos;
}

zobrist::Hash
Position::compute_zobrist() const {
    zobrist::Hash hash = 0;
    for (const Square sq : SQUARES) {
        if (piece_at(sq) != NO_PIECE) zobrist::flip_piece(hash, piece_at(sq), sq);
    }

    if (ep_square() != NO_SQUARE) zobrist::flip_ep(hash, file_of(ep_square()));

    if (side_to_move() == BLACK) zobrist::flip_color(hash);

    zobrist::flip_castling_rights(hash, castling_rights().mask());
    return hash;
}

Bitboard
Position::attacking_sq(const Square sq, const Bitboard occ) const {
    // if a piece attacks a square sq2 from a square sq1 it would attack sq1 from sq2
    // exception made for pawns where this is true only with reversed colors
    return ((attacks::of<ROOK>(sq, occ) & occupancy(ROOK, QUEEN)) |
            (attacks::of<BISHOP>(sq, occ) & occupancy(BISHOP, QUEEN)) |
            (attacks::of<KNIGHT>(sq, occ) & occupancy(KNIGHT)) |
            (attacks::of<PAWN>(sq, occ, BLACK) & occupancy(WHITE, PAWN)) |
            (attacks::of<PAWN>(sq, occ, WHITE) & occupancy(BLACK, PAWN)) |
            (attacks::of<KING>(sq, occ) & occupancy(KING))) &
           occ;
}

bool
Position::is_attacking_sq(const Square sq, const Color c) const {
    // if a piece attacks a square sq2 from a square sq1 it would attack sq1 from sq2
    // exception made for pawns where this is true only with reversed colors
    const Bitboard occ = occupancy();
    return (attacks::of<KNIGHT>(sq, occ) & occupancy(c, KNIGHT)) != bb::empty() ||
           (attacks::of<PAWN>(sq, occ, ~c) & occupancy(c, PAWN)) != bb::empty() ||
           (attacks::of<KING>(sq, occ) & occupancy(c, KING)) != bb::empty() ||
           (attacks::of<BISHOP>(sq, occ) & occupancy(c, BISHOP, QUEEN)) != bb::empty() ||
           (attacks::of<ROOK>(sq, occ) & occupancy(c, ROOK, QUEEN)) != bb::empty();
}

template <PieceType slider>
void
Position::update_slider_checks_and_pins(const Color c) {
    static_assert(slider == BISHOP || slider == ROOK);
    const Bitboard enemies = occupancy(~c, slider, QUEEN) & attacks::pseudo<slider>(ksq(c));
    for (const Square sq : enemies) {
        const auto line       = attacks::between(sq, ksq(c));
        const auto on_line    = line & occupancy();
        const auto n_blockers = on_line.popcount();
        if (n_blockers == 0) {
            // check mask also contains all squares between the long range attacker and the king
            m_check_mask[idx(c)] |= line;
        }
        if (n_blockers == 1) {
            // blockers can be of any color
            // blocker from same color are pinned from other color can do a discovered check
            m_blockers[idx(c)] |= on_line;
        }
    }
}

void
Position::update_checkers_and_blockers(const Color c) {
    m_blockers[idx(c)]   = bb::empty();
    m_check_mask[idx(c)] = attacking_sq(ksq(c)) & occupancy(~c);

    update_slider_checks_and_pins<BISHOP>(c);
    update_slider_checks_and_pins<ROOK>(c);
}

void
Position::update() {
    m_global_occupancy = occupancy(WHITE) | occupancy(BLACK);
    m_ksq = {to_enum<Square>(occupancy(WHITE, KING).get_lsb()), to_enum<Square>(occupancy(BLACK, KING).get_lsb())};
    update_checkers_and_blockers(side_to_move());
    update_checkers_and_blockers(~side_to_move());
}

void
Position::set_piece(const Piece piece, const Square sq) {
    assert(piece != NO_PIECE);
    assert(sq != NO_SQUARE);
    assert(!is_occupied(sq));
    m_pieces_type_occupancy[idx(type_of(piece))] |= Bitboard(sq);
    m_color_occupancy[idx(color_of(piece))] |= Bitboard(sq);
    m_pieces[idx(sq)] = piece;
}

void
Position::remove_piece(const Square sq) {
    assert(sq != NO_SQUARE);
    const Piece pc = piece_at(sq);
    m_pieces_type_occupancy[idx(type_of(pc))] &= ~Bitboard(sq);
    m_color_occupancy[idx(color_of(pc))] &= ~Bitboard(sq);
    m_pieces[idx(sq)] = NO_PIECE;
}

void
Position::move_piece(const Square from, const Square to) {
    const Piece piece = piece_at(from);
    remove_piece(from);
    set_piece(piece, to);
}

void
Position::do_move(const Move move) {
    zobrist::flip_color(m_hash);

    if (ep_square() != NO_SQUARE) {
        zobrist::flip_ep(m_hash, file_of(ep_square()));
    }

    m_halfmove_clock++;
    m_fullmove_clock += as_int<uint16_t>(m_color == BLACK);
    m_color     = ~m_color;
    m_ep_square = NO_SQUARE;
    m_captured  = NO_PIECE;
    m_move      = move;
    m_moved     = NO_PIECE;

    if (move == Move::null()) {
        update();
        return;
    }

    m_moved = piece_at(move.from_sq());

    const Square from = move.from_sq();
    const Square to   = move.to_sq();
    Piece        pc   = piece_at(from);
    const Color  us   = color_of(pc);

    assert(us == ~side_to_move());

    const Direction up = us == WHITE ? NORTH : SOUTH;

    const auto lost = m_crs.lost_from_move(move);
    m_crs.remove(lost);
    zobrist::flip_castling_rights(m_hash, lost.mask());

    if (move.type_of() == CASTLING) {
        const auto castling_type = move.castling_type();
        assert(CastlingRights{lost}.has(castling_type));
        auto [k_from, k_to] = king_move(castling_type);
        auto [r_from, r_to] = rook_move(castling_type);

        move_piece(r_from, r_to);
        move_piece(k_from, k_to);

        zobrist::move_piece(m_hash, make_piece(us, KING), k_from, k_to);
        zobrist::move_piece(m_hash, make_piece(us, ROOK), r_from, r_to);

        update();
        return;
    }

    if (type_of(pc) == PAWN || is_occupied(to)) {
        m_halfmove_clock = 0;
    }

    if (move.type_of() == NORMAL || move.type_of() == PROMOTION) {

        // capture
        if (is_occupied(to)) {
            assert(color_at(to) == ~us);

            m_captured = piece_at(to);
            zobrist::flip_piece(m_hash, piece_at(to), to);
            remove_piece(to);
        }
        // set new ep square
        else if (type_of(pc) == PAWN && static_cast<int>(idx(to)) - static_cast<int>(idx(from)) == 2 * offset(up)) {
            // only set if an enemy pawn can capture en passant
            if ((attacks::pseudo<PAWN>(to - up, us) & occupancy(~us, PAWN)).any()) {
                m_ep_square = from + up;
                zobrist::flip_ep(m_hash, file_of(from));
            }
        }
    }
    if (move.type_of() == EN_PASSANT) {
        const auto to_ep = to - up;
        zobrist::flip_piece(m_hash, make_piece(~us, PAWN), to_ep);
        remove_piece(to_ep);
    }
    if (move.type_of() == PROMOTION) {
        pc = make_piece(us, move.promotion_type());
        remove_piece(from);
        set_piece(pc, from);
        zobrist::promote_piece(m_hash, us, type_of(pc), from);
    }
    move_piece(from, to);
    zobrist::move_piece(m_hash, pc, from, to);

    update();
}


} // namespace chepp
