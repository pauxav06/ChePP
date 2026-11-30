#include "movegen.h"

#include "attacks.h"
#include "uci_notation.h"

namespace chepp {

namespace {

// Adds a move to each target square from the square `step` behind it.
template <MoveType T>
void
add_moves(MoveList& list, const Bitboard targets, const Direction step) {
    for (const Square to : targets) list.push_back(Move::make<T>(to - step, to));
}

void
add_promotions(MoveList& list, const Bitboard targets, const Direction step) {
    for (const Square to : targets) {
        for (const auto pt : {QUEEN, ROOK, KNIGHT, BISHOP}) list.push_back(Move::make<PROMOTION>(to - step, to, pt));
    }
}

template <Color c>
void
gen_pawn_moves(const Position& pos, MoveList& list) {
    constexpr Direction up{relative_dir<c, NORTH>};
    constexpr Direction down{relative_dir<c, SOUTH>};
    constexpr Direction up_right{relative_dir<c, NORTH_EAST>};
    constexpr Direction up_left{relative_dir<c, NORTH_WEST>};

    constexpr Bitboard promotion_rank{relative_rank(c, RANK_7)};
    constexpr Bitboard third_rank{relative_rank(c, RANK_3)};
    const Bitboard     check_mask = pos.check_mask(c).is_empty() ? bb::full() : pos.check_mask(c);
    const Bitboard     available  = ~pos.occupancy();
    const Bitboard     enemy      = pos.occupancy(~c);
    const Bitboard     pawns      = pos.occupancy(c, PAWN);
    const Bitboard     ep_bb      = pos.ep_square() == NO_SQUARE ? bb::empty() : bb(pos.ep_square());

    // pushes
    {
        Bitboard single_push = shift<up>(pawns & ~promotion_rank) & available;
        Bitboard double_push = shift<up>(single_push & third_rank) & available & check_mask;
        single_push &= check_mask;

        add_moves<NORMAL>(list, single_push, up);
        for (const Square to : double_push) list.push_back(Move::make<NORMAL>(to - up - up, to));
    }
    // promotions
    if (const Bitboard promotions = pawns & promotion_rank; promotions.any()) {
        add_promotions(list, shift<up>(promotions) & available & check_mask, up);
        add_promotions(list, shift<up_right>(promotions) & enemy & check_mask, up_right);
        add_promotions(list, shift<up_left>(promotions) & enemy & check_mask, up_left);
    }
    // captures; en passant also resolves a check by the pawn it captures
    {
        auto add_captures = [&pos, &list](const Bitboard targets, const Direction step) {
            for (const Square to : targets) {
                if (to == pos.ep_square())
                    list.push_back(Move::make<EN_PASSANT>(to - step, to));
                else
                    list.push_back(Move::make<NORMAL>(to - step, to));
            }
        };
        const Bitboard ep_capture_mask   = (check_mask & shift<down>(ep_bb)).any() ? ep_bb : bb::empty();
        const Bitboard possible_captures = (enemy | ep_bb) & (check_mask | ep_capture_mask);
        add_captures(shift<up_right>(pawns & ~promotion_rank) & possible_captures, up_right);
        add_captures(shift<up_left>(pawns & ~promotion_rank) & possible_captures, up_left);
    }
}

template <PieceType pc>
void
gen_pc_moves(const Position& pos, MoveList& list) {
    const Color    c = pos.side_to_move();
    const Bitboard check_mask{pos.check_mask(c).is_empty() ? bb::full() : pos.check_mask(c)};

    for (const Square from : pos.occupancy(c, pc)) {
        for (const Square to : attacks::of<pc>(from, pos.occupancy()) & ~pos.occupancy(c) & check_mask) {
            list.push_back(Move::make<NORMAL>(from, to));
        }
    }
}

void
gen_king_moves(const Position& pos, MoveList& list) {
    const Color    c     = pos.side_to_move();
    const Square   from  = pos.ksq(c);
    const Bitboard moves = attacks::of<KING>(from, pos.occupancy());

    for (const auto to : moves & (~pos.occupancy() | pos.occupancy(~c))) {
        list.push_back(Move::make<NORMAL>(from, to));
    }

    const CastlingRights rights = pos.castling_rights();

    if (pos.check_mask(c) != bb::empty() || !rights.has_any_color(c)) return;

    for (const auto side : {KINGSIDE, QUEENSIDE}) {
        if (const auto type = make_castling_type(c, side); rights.has(type)) {
            auto [k_from, k_to] = king_move(type);
            auto [r_from, r_to] = rook_move(type);
            assert(pos.piece_at(k_from) == make_piece(c, KING));
            bool            safe = (attacks::between(k_from, r_from) & pos.occupancy()) == bb::empty();
            const Direction dir  = direction_from(k_from, k_to);
            assert(dir != NO_DIRECTION);
            for (auto sq = k_from + dir; sq != k_to && safe; sq = sq + dir) {
                safe &= !pos.is_attacking_sq(sq, ~c);
            }
            if (safe) list.push_back(Move::make<CASTLING>(k_from, k_to, type));
        }
    }
}

template <Color c>
MoveList
pseudo_legal_moves_for(const Position& pos) {
    MoveList  list;
    const int n_checkers = pos.checkers(c).popcount();
    assert(n_checkers <= 2);

    if (n_checkers != 2) {
        gen_pawn_moves<c>(pos, list);
        gen_pc_moves<BISHOP>(pos, list);
        gen_pc_moves<KNIGHT>(pos, list);
        gen_pc_moves<ROOK>(pos, list);
        gen_pc_moves<QUEEN>(pos, list);
    }
    gen_king_moves(pos, list);
    return list;
}

template <Color c>
bool
is_legal_for(const Position& pos, const Move move) {
    constexpr Direction down    = c == WHITE ? SOUTH : NORTH;
    const auto          from_bb = Bitboard(move.from_sq());
    const auto          to_bb   = Bitboard(move.to_sq());

    if (pos.ksq(c) == move.from_sq()) {
        // cannot move along the ray of a long range piece
        Bitboard long_range = pos.checkers(c) & pos.occupancy(~c, ROOK, BISHOP, QUEEN);
        while (long_range != bb::empty()) {
            if (const auto sq = to_enum<Square>(long_range.pop_lsb());
                attacks::aligned(sq, move.from_sq(), move.to_sq()) && move.to_sq() != sq) {
                return false;
            }
        }
        // cannot move to a square that is attacked
        if (pos.is_attacking_sq(move.to_sq(), ~c)) {
            return false;
        }
    } else if (move.type_of() == NORMAL || move.type_of() == PROMOTION) {
        // check for pins
        // if the piece is a blocker
        if ((Bitboard(move.from_sq()) & pos.blockers(c)) != bb::empty()) {
            // and if it is not moving along the line it is pinned to
            if ((Bitboard(move.to_sq()) & attacks::line(move.from_sq(), pos.ksq(c))) == bb::empty()) {
                // we are breaking the pin, move is illegal
                return false;
            }
        }
    } else if (move.type_of() == EN_PASSANT) {
        // en passant can create discovered checks so we check for any long range attack
        // we know they have not moved. therefore we only need to update global occupancy to cast rays
        // we check if rays intersect with any long range and if they do that means a there is a check
        const Bitboard ep_occupancy = ((pos.occupancy() & ~from_bb) | to_bb) & ~shift<down>(to_bb);
        if ((pos.occupancy(~c, BISHOP, QUEEN) & attacks::of<BISHOP>(pos.ksq(c), ep_occupancy)) != bb::empty() ||
            (pos.occupancy(~c, ROOK, QUEEN) & attacks::of<ROOK>(pos.ksq(c), ep_occupancy)) != bb::empty()) {
            return false;
        }
    }
    return true;
}

// the pseudo-legal moves of the piece type on `from` only
template <Color c>
MoveList
pseudo_legal_moves_of(const Position& pos, const PieceType pt) {
    MoveList list;
    if (pt != KING && pos.checkers(c).popcount() == 2) return list;
    switch (pt) {
        case PAWN: gen_pawn_moves<c>(pos, list); break;
        case KNIGHT: gen_pc_moves<KNIGHT>(pos, list); break;
        case BISHOP: gen_pc_moves<BISHOP>(pos, list); break;
        case ROOK: gen_pc_moves<ROOK>(pos, list); break;
        case QUEEN: gen_pc_moves<QUEEN>(pos, list); break;
        case KING: gen_king_moves(pos, list); break;
        default: break;
    }
    return list;
}

} // namespace

bool
is_pseudo_legal(const Position& pos, const Move move) noexcept {
    if (!move.is_ok()) return false;
    const Piece pc = pos.piece_at(move.from_sq());
    if (pc == NO_PIECE || color_of(pc) != pos.side_to_move()) return false;
    const MoveList moves = pos.side_to_move() == WHITE ? pseudo_legal_moves_of<WHITE>(pos, type_of(pc))
                                                       : pseudo_legal_moves_of<BLACK>(pos, type_of(pc));
    return ranges::find(moves, move) != moves.end();
}

MoveList
pseudo_legal_moves(const Position& pos) noexcept {
    return pos.side_to_move() == WHITE ? pseudo_legal_moves_for<WHITE>(pos) : pseudo_legal_moves_for<BLACK>(pos);
}

MoveList
legal_moves(const Position& pos) noexcept {
    MoveList legal;
    for (const Move m : pseudo_legal_moves(pos)) {
        if (is_legal(pos, m)) legal.push_back(m);
    }
    return legal;
}

Usize
perft(const Position& pos, const int depth) noexcept {
    if (depth <= 0) {
        return 1;
    }
    const MoveList moves = legal_moves(pos);
    if (depth == 1) {
        return moves.size();
    }
    Usize nodes = 0;
    for (const Move move : moves) {
        Position next{pos};
        next.do_move(move);
        nodes += perft(next, depth - 1);
    }
    return nodes;
}

void
perft_divide(const Position& prev, const int depth) noexcept {
    MoveList l     = legal_moves(prev);
    size_t   total = 0;

    for (auto mv : l) {
        Position next = prev;
        next.do_move(mv);

        const size_t nodes = perft(next, depth - 1);

        fmt::println(stdout, "{} {}: {}", uci::text(prev.piece_at(mv.from_sq())), uci::text(mv), nodes);

        total += nodes;
    }
    fmt::println(stdout, "Total {}", total);
}

bool
is_legal(const Position& pos, const Move move) noexcept {
    return pos.side_to_move() == WHITE ? is_legal_for<WHITE>(pos, move) : is_legal_for<BLACK>(pos, move);
}

bool
is_legal_move(const Position& pos, const Move move) {
    const auto moves = legal_moves(pos);
    return ranges::find(moves, move) != moves.end();
}

} // namespace chepp
