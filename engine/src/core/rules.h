#ifndef CHEPP_RULES_H
#define CHEPP_RULES_H

#include "position.h"

namespace chepp {

// Neither side can mate: bare kings, a single minor piece, or same-colored bishops.
[[nodiscard]] bool is_insufficient_material(const Position& pos);

} // namespace chepp

#endif // CHEPP_RULES_H
