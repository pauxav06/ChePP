#ifndef CHEPP_DISPLAY_H
#define CHEPP_DISPLAY_H

#include "position.h"

#include <string>

namespace chepp {

// Multi-line, human-readable board with state and FEN, for debugging.
[[nodiscard]] std::string to_diagram(const Position& pos);

} // namespace chepp

#endif // CHEPP_DISPLAY_H
