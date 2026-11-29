#ifndef CHEPP_NNUE_UTILS_H_
#define CHEPP_NNUE_UTILS_H_

#include "core.h"

#include <any>
#include <cstddef>
#include <functional>
#include <memory_resource>
#include <typeindex>
#include <vector>

namespace chepp::nnue::utils {

class AlignedAllocatorResource final : public std::pmr::memory_resource {
    void* do_allocate(std::size_t bytes, std::size_t alignment) override;
    void  do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override;
    [[nodiscard]] bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }
};

inline AlignedAllocatorResource& aligned_allocator_resource() noexcept {
    static AlignedAllocatorResource allocator;
    return allocator;
}

// std::vector with SIMD-aligned storage. Copies keep the aligned resource.
template <typename T>
class SimdBuffer : public std::pmr::vector<T> {
    using Base = std::pmr::vector<T>;

  public:
    SimdBuffer() : Base(&aligned_allocator_resource()) {}
    explicit SimdBuffer(const std::size_t n) : Base(n, &aligned_allocator_resource()) {}
    SimdBuffer(const SimdBuffer& other) : Base(other, &aligned_allocator_resource()) {}
    SimdBuffer(SimdBuffer&&) noexcept            = default;
    SimdBuffer& operator=(const SimdBuffer&)     = default;
    SimdBuffer& operator=(SimdBuffer&&) noexcept = default;
    ~SimdBuffer()                                = default;
};

template <typename T>
concept Hashable = requires(T t) {
    { std::hash<T>{}(t) } -> std::convertible_to<std::size_t>;
};

class RuntimeValue {
  public:
    using EqualFn = bool (*)(const std::any&, const std::any&);

    template <Hashable T>
    explicit RuntimeValue(T v) : m_hash(std::hash<T>{}(v)), m_value(std::move(v)), m_equals(equal<T>) {}

    bool operator==(const RuntimeValue& other) const { return m_equals(m_value, other.m_value); }
    bool operator!=(const RuntimeValue& other) const { return !(*this == other); }
    [[nodiscard]] std::size_t hash() const { return m_hash; }

  private:
    std::size_t m_hash;
    std::any    m_value;
    EqualFn     m_equals;

    template <typename T>
    static bool equal(const std::any& lhs, const std::any& rhs) noexcept {
        const T* t_lhs = std::any_cast<T>(&lhs);
        const T* t_rhs = std::any_cast<T>(&rhs);
        return t_lhs != nullptr && t_rhs != nullptr && *t_lhs == *t_rhs;
    }
};

} // namespace chepp::nnue::utils

template <>
struct std::hash<chepp::nnue::utils::RuntimeValue> {
    std::size_t operator()(const chepp::nnue::utils::RuntimeValue& v) const noexcept { return v.hash(); }
};

#endif // CHEPP_NNUE_UTILS_H_
