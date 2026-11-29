#include "attacks.h"

#include "generated/from_to.h"
#include "generated/lines.h"

#if USE_PEXT
#include "generated/magic_bishops_pext.h"
#include "generated/magic_rooks_pext.h"
#else
#include "generated/magic_bishops.h"
#include "generated/magic_rooks.h"
#endif

#include <mutex>

namespace chepp::attacks::detail {

constinit Magics<ROOK>   ROOK_MAGICS{};
constinit Magics<BISHOP> BISHOP_MAGICS{};
constinit bool           INITIALIZED = false;

} // namespace chepp::attacks::detail

namespace chepp::attacks {

void
init() noexcept {
    using namespace detail;
    static std::once_flag once;
    std::call_once(once, [] {
        utils::read_range(LINES, GENERATED_LINES.begin());
        utils::read_range(SEGMENTS, GENERATED_FROM_TO.begin());
#if USE_PEXT
        BISHOP_MAGICS.read(GENERATED_MAGIC_BISHOPS_PEXT.begin());
        ROOK_MAGICS.read(GENERATED_MAGIC_ROOKS_PEXT.begin());
#else
        BISHOP_MAGICS.read(GENERATED_MAGIC_BISHOPS.begin());
        ROOK_MAGICS.read(GENERATED_MAGIC_ROOKS.begin());
#endif
        INITIALIZED = true;
    });
}

} // namespace chepp::attacks
