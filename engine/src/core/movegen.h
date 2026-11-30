#ifndef CHEPP_MOVEGEN_H
#define CHEPP_MOVEGEN_H

#include "position.h"
#include "types.h"

namespace chepp {

// Moves that follow piece movement rules and resolve checks, but may still expose the king
// (pinned pieces, king steps into an attacked square). Filter with Position::is_legal.
[[nodiscard]] MoveList pseudo_legal_moves(const Position& pos) noexcept;

[[nodiscard]] MoveList legal_moves(const Position& pos) noexcept;

// Whether `move` is one of pseudo_legal_moves(pos), for moves of unknown origin (transposition table).
[[nodiscard]] bool is_pseudo_legal(const Position& pos, Move move) noexcept;

// Whether a pseudo-legal move keeps the mover's king safe.
[[nodiscard]] bool is_legal(const Position& pos, Move move) noexcept;

// Whether `move` is one of legal_moves(pos). Generates all moves: for validating user input.
[[nodiscard]] bool is_legal_move(const Position& pos, Move move);

// Number of leaf nodes `depth` plies below `pos`.
[[nodiscard]] Usize perft(const Position& pos, int depth) noexcept;

// Prints the perft count below each move of `pos`, then the total.
void perft_divide(const Position& pos, int depth) noexcept;

} // namespace chepp

#endif // CHEPP_MOVEGEN_H
