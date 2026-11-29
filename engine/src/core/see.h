#ifndef CHEPP_SEE_H
#define CHEPP_SEE_H

#include "position.h"

namespace chepp {

// Static exchange evaluation: material balance (centipawns, mover's view) of the capture sequence
// on the move's destination, both sides always recapturing with their least valuable piece.
[[nodiscard]] int see(const Position& pos, Move move);

} // namespace chepp

#endif // CHEPP_SEE_H
