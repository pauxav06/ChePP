#include "utils.h"

#include <hwy/aligned_allocator.h>

namespace chepp::nnue::utils {

void* AlignedAllocatorResource::do_allocate(const std::size_t bytes, const std::size_t alignment) {
    HWY_ASSERT(alignment <= HWY_ALIGNMENT);
    void* ptr = hwy::AllocateAlignedBytes(bytes == 0 ? 1 : bytes, nullptr, nullptr);
    HWY_ASSERT(ptr != nullptr);
    return ptr;
}

void AlignedAllocatorResource::do_deallocate(void* ptr, std::size_t, std::size_t) {
    hwy::FreeAlignedBytes(ptr, nullptr, nullptr);
}

} // namespace chepp::nnue::utils
