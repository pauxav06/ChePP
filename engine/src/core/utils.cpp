#include "utils.h"

#include <hwy/base.h>

namespace chepp::utils {

uint64_t
mul_hi64(const uint64_t a, const uint64_t b) noexcept {
    uint64_t hi = 0;
    hwy::Mul128(a, b, &hi);
    return hi;
}

} // namespace chepp::utils
