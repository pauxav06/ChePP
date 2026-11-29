#ifndef POSITION_H_INCLUDED
#define POSITION_H_INCLUDED

#include "bitboard.h"
#include "error.h"
#include "types.h"
#include "zobrist.h"

#include <array>
#include <string>

namespace chepp {

// Board state plus a cache of derived data (occupancy, king squares, checks, pins).
// Copy it, then do_move() the copy, to explore a line.
class Position {
  public:
    Position() = default;

    // Rejects positions that cannot be searched: wrong king count, pawns on the back ranks,
    // castling rights without king and rook in place, a bad en passant square, or the side not to
    // move in check. An en passant square no pawn can capture is dropped, as do_move() does.
    [[nodiscard]] static Result<Position> from_fen(const Fen& fen);

    // ---- state

    [[nodiscard]] Color          side_to_move() const { return m_color; }
    [[nodiscard]] CastlingRights castling_rights() const { return m_crs; }
    [[nodiscard]] Square         ep_square() const { return m_ep_square; }
    [[nodiscard]] uint16_t       halfmove_clock() const { return m_halfmove_clock; }
    [[nodiscard]] uint16_t       full_move_clock() const { return m_fullmove_clock; }
    [[nodiscard]] zobrist::Hash  hash() const { return m_hash; }

    // the move that led to this position, the piece it moved and the piece it captured
    [[nodiscard]] Move  move() const { return m_move; }
    [[nodiscard]] Piece moved() const { return m_moved; }
    [[nodiscard]] Piece captured() const { return m_captured; }

    [[nodiscard]] const std::array<Piece, N_SQUARES>& pieces() const { return m_pieces; }
    [[nodiscard]] Piece     piece_at(const Square sq) const { return m_pieces[idx(sq)]; }
    [[nodiscard]] PieceType piece_type_at(const Square sq) const { return type_of(piece_at(sq)); }
    [[nodiscard]] Color     color_at(const Square sq) const { return color_of(piece_at(sq)); }
    [[nodiscard]] bool      is_occupied(const Square sq) const { return piece_at(sq) != NO_PIECE; }
    [[nodiscard]] Square    ksq(const Color c) const { return m_ksq[idx(c)]; }

    // ---- occupancy

    [[nodiscard]] Bitboard occupancy() const { return m_global_occupancy; }
    [[nodiscard]] Bitboard occupancy(const Color c) const { return m_color_occupancy[idx(c)]; }
    [[nodiscard]] Bitboard occupancy(const PieceType pt) const { return m_pieces_type_occupancy[idx(pt)]; }

    // union of the given piece types
    template <std::same_as<PieceType>... Ts>
    [[nodiscard]] Bitboard
    occupancy(const PieceType first, const PieceType second, const Ts... rest) const {
        return (occupancy(first) | occupancy(second) | ... | occupancy(rest));
    }
    template <std::same_as<PieceType>... Ts>
    [[nodiscard]] Bitboard
    occupancy(const Color c, const PieceType first, const Ts... rest) const {
        if constexpr (sizeof...(rest) == 0) {
            return occupancy(first) & occupancy(c);
        } else {
            return occupancy(first, rest...) & occupancy(c);
        }
    }

    // ---- attacks and checks

    // pieces of both colors attacking `sq`, given the occupancy `occ`
    [[nodiscard]] Bitboard attacking_sq(Square sq, Bitboard occ) const;
    [[nodiscard]] Bitboard attacking_sq(const Square sq) const { return attacking_sq(sq, occupancy()); }
    [[nodiscard]] bool     is_attacking_sq(Square sq, Color c) const;

    // enemy pieces giving check to `c`
    [[nodiscard]] Bitboard checkers(const Color c) const { return m_check_mask[idx(c)] & occupancy(~c); }
    // checkers of `c` plus the squares between sliding checkers and the king
    [[nodiscard]] Bitboard check_mask(const Color c) const { return m_check_mask[idx(c)]; }
    // pieces (of either color) that are the only piece between an enemy slider and the king of `c`
    [[nodiscard]] Bitboard blockers(const Color c) const { return m_blockers[idx(c)]; }
    [[nodiscard]] bool     in_check(const Color c) const { return checkers(c) != bb::empty(); }

    // ---- moves

    [[nodiscard]] bool
    is_capture(const Move move) const {
        const Direction down           = side_to_move() == WHITE ? SOUTH : NORTH;
        const Square    capture_square = move.type_of() == EN_PASSANT ? move.to_sq() + down : move.to_sq();
        return is_occupied(capture_square);
    }
    [[nodiscard]] Piece
    captured_by_move(const Move move) const {
        assert(is_capture(move));
        return move.type_of() == EN_PASSANT ? make_piece(~side_to_move(), PAWN) : piece_at(move.to_sq());
    }
    [[nodiscard]] bool is_quiet(const Move move) const { return move.type_of() != PROMOTION && !is_capture(move); }
    [[nodiscard]] bool is_tactical(const Move move) const { return is_capture(move) || move.type_of() == PROMOTION; }

    // Plays a pseudo-legal move (see movegen.h), or Move::null().
    void do_move(Move move);

  private:
    [[nodiscard]] zobrist::Hash compute_zobrist() const;

    void set_piece(Piece piece, Square sq);
    void remove_piece(Square sq);
    void move_piece(Square from, Square to);

    // recomputes the cache from the piece placement
    void update();
    void update_checkers_and_blockers(Color c);
    template <PieceType slider>
    void update_slider_checks_and_pins(Color c);

    zobrist::Hash                       m_hash{};
    std::array<Piece, N_SQUARES>        m_pieces = filled<Piece, N_SQUARES>(NO_PIECE);
    std::array<Bitboard, N_COLORS>      m_color_occupancy{};
    std::array<Bitboard, N_PIECE_TYPES> m_pieces_type_occupancy{};
    CastlingRights                      m_crs{};
    Color                               m_color{WHITE};
    uint16_t                            m_halfmove_clock = 0;
    uint16_t                            m_fullmove_clock = 1;
    Square                              m_ep_square{NO_SQUARE};
    Piece                               m_captured{NO_PIECE};
    Move                                m_move{};
    Piece                               m_moved{NO_PIECE};

    // cache, recomputed by update()
    Bitboard                       m_global_occupancy{};
    std::array<Square, N_COLORS>   m_ksq = filled<Square, N_COLORS>(NO_SQUARE);
    std::array<Bitboard, N_COLORS> m_blockers{};
    std::array<Bitboard, N_COLORS> m_check_mask{};
};

[[nodiscard]] inline Fen
to_fen(const Position& pos) {
    return {pos.pieces(), pos.side_to_move(), pos.castling_rights(), pos.ep_square(), pos.halfmove_clock(),
            pos.full_move_clock()};
}

} // namespace chepp

#endif
