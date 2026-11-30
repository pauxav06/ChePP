#ifndef CHEPP_UTILS_H
#define CHEPP_UTILS_H

#include "expected.h"
#include "format.h"
#include "span.h"
#include "ranges.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <string_view>
#include <type_traits>
#include <vector>
#include <iostream>
#include <cstdlib>

#include <functional>
#include <hedley.h>
#include <bit>

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace chepp::utils {
    template <typename T>
    struct type_name;

    template <>
    struct type_name<std::int8_t> {
        static constexpr std::string_view value = "int8_t";
    };
    template <>
    struct type_name<std::int16_t> {
        static constexpr std::string_view value = "int16_t";
    };
    template <>
    struct type_name<std::int32_t> {
        static constexpr std::string_view value = "int32_t";
    };
    template <>
    struct type_name<std::int64_t> {
        static constexpr std::string_view value = "int64_t";
    };

    template <>
    struct type_name<std::uint8_t> {
        static constexpr std::string_view value = "uint8_t";
    };
    template <>
    struct type_name<std::uint16_t> {
        static constexpr std::string_view value = "uint16_t";
    };
    template <>
    struct type_name<std::uint32_t> {
        static constexpr std::string_view value = "uint32_t";
    };
    template <>
    struct type_name<std::uint64_t> {
        static constexpr std::string_view value = "uint64_t";
    };

    template <>
    struct type_name<float> {
        static constexpr std::string_view value = "float";
    };
    template <>
    struct type_name<double> {
        static constexpr std::string_view value = "double";
    };
    template <>
    struct type_name<long double> {
        static constexpr std::string_view value = "long double";
    };
    template <typename T>
    inline constexpr std::string_view type_name_v = type_name<T>::value;

    template <typename T>
        requires std::is_integral_v<T>
    constexpr T
    pad_up(const T n, const T m) noexcept {
        return ((n + m - 1) / m) * m;
    }

    template <typename T>
        requires std::is_integral_v<T>
    constexpr T
    pad_down(const T x, const T n) noexcept {
        if (n == 0) return x;
        return (x >= 0) ? (x / n) * n : ((x - n + 1) / n) * n;
    }

    template <typename T>
        requires std::is_integral_v<T>
    constexpr bool
    is_power_of_two(const T x) {
        return x != 0 && (x & (x - 1)) == 0;
    }

    using extent_type = std::size_t;

    // TODO fix this with a safe function
    template <typename Container>
    void
    fill_random(Container&                     c,
                typename Container::value_type min  = std::numeric_limits<typename Container::value_type>::min(),
                typename Container::value_type max  = std::numeric_limits<typename Container::value_type>::max(),
                unsigned                       seed = 1234) {
        using T = Container::value_type;
        std::mt19937 rng(seed);

        using dist_t = std::conditional_t<std::is_integral_v<T>,
                                          std::conditional_t<std::is_signed_v<T>,
                                                             std::uniform_int_distribution<std::intmax_t>,
                                                             std::uniform_int_distribution<std::uintmax_t>>,
                                          std::uniform_real_distribution<long double>>;
        using res_t  = typename dist_t::result_type;

        dist_t dist(min, max);

        for (auto& x : c) {
            x = static_cast<T>(std::clamp(dist(rng), static_cast<res_t>(min), static_cast<res_t>(max)));
        }
    }

    template <int Begin, int End, int Step = 1, typename Func, std::size_t... Is>
    HEDLEY_ALWAYS_INLINE constexpr void
    constexpr_for_impl(Func&& f, std::index_sequence<Is...>) {
        (f(std::integral_constant<std::size_t, Begin + Is * Step>{}), ...);
    }

    template <int Begin, int End, int Step = 1, typename Func>
    requires ((End - Begin) % Step == 0)
    HEDLEY_ALWAYS_INLINE constexpr void
    constexpr_for(Func&& f) {
        constexpr std::size_t N = (End - Begin) / Step;
        constexpr_for_impl<Begin, End, Step>(
            std::forward<Func>(f),
            std::make_index_sequence<N>{}
        );
    }

    template <typename Tuple, typename F, std::size_t... I>
    HEDLEY_ALWAYS_INLINE constexpr void
    tuple_for_each_impl(Tuple&& t, F&& f, std::index_sequence<I...>) {
        (f(std::integral_constant<std::size_t, I>{}, std::get<I>(t)), ...);
    }

    template <typename Tuple, typename F>
    HEDLEY_ALWAYS_INLINE constexpr void
    tuple_for_each(Tuple&& t, F&& f) {
        constexpr std::size_t N =
            std::tuple_size_v<std::remove_reference_t<Tuple>>;

        tuple_for_each_impl(
            std::forward<Tuple>(t),
            std::forward<F>(f),
            std::make_index_sequence<N>{}
        );
    }

    template <typename F, std::size_t... Is>
    HEDLEY_ALWAYS_INLINE constexpr auto
    make_tuple_from_sequence(F&& f, std::index_sequence<Is...>) {
        return std::tuple{f(std::integral_constant<std::size_t, Is>{})...};
    }

    template <std::size_t N, typename F>
    HEDLEY_ALWAYS_INLINE constexpr auto
    make_tuple(F&& f) {
        return make_tuple_from_sequence(
            std::forward<F>(f),
            std::make_index_sequence<N>{}
        );
    }

    template <typename F, std::size_t... Is>
    HEDLEY_ALWAYS_INLINE constexpr auto
    make_array_from_sequence(F&& f, std::index_sequence<Is...>) {
        using T = std::decay_t<decltype(f(std::integral_constant<std::size_t, 0>{}))>;
        return std::array<T, sizeof...(Is)>{ f(std::integral_constant<std::size_t, Is>{})... };
    }

    template <std::size_t N, typename F>
    HEDLEY_ALWAYS_INLINE constexpr auto
    make_array(F&& f) {
        return make_array_from_sequence(
            std::forward<F>(f),
            std::make_index_sequence<N>{}
        );
    }

    template <typename T>
    HEDLEY_ALWAYS_INLINE void
    prefetch([[maybe_unused]] const T* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(ptr);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0);
#endif
    }

    // high 64 bits of the 128-bit product a * b
    [[nodiscard]] uint64_t mul_hi64(uint64_t a, uint64_t b) noexcept;

    // https://en.cppreference.com/w/cpp/numeric/byteswap.html
    template<std::integral T>
    constexpr T byteswap(T value) noexcept
    {
        static_assert(std::has_unique_object_representations_v<T>,
                      "T may not have padding bits");
        auto value_representation = std::bit_cast<std::array<std::byte, sizeof(T)>>(value);
        std::ranges::reverse(value_representation);
        return std::bit_cast<T>(value_representation);
    }

    template <typename T>
    auto le(const T& value) {
        if constexpr (std::endian::little != std::endian::native) {
            return byteswap(value);
        } else {
            return value;
        }
    }

    template<typename R>
    concept byte_output_range = ranges::contiguous_range<R> && std::same_as<ranges::range_value_t<R>, uint8_t>;

    template<typename R>
    concept byte_input_range = ranges::contiguous_range<R> && std::same_as<ranges::range_value_t<R>, const uint8_t>;

    template <typename T, std::input_iterator It>
    It read(T& res, It in) {
        std::array<uint8_t, sizeof(T)> data;
        for (auto& b : data) {
            b = *in++;
        }
        res = le(std::bit_cast<T>(data));
        return in;
    }

    template <typename T, std::output_iterator<uint8_t> It>
    It write(const T& val, It out) {
        auto data = std::bit_cast<std::array<uint8_t, sizeof(T)>>(le(val));
        for (auto b : data) {
            *out++ = b;
        }
        return out;
    }

    template <typename R, std::output_iterator<uint8_t> It>
    It write_range(const R& r, It out) {
        ranges::for_each(r, [&] (const auto& v) { out = write(v, out); });
        return out;
    }

    template <typename R, std::input_iterator It>
    It read_range(R& r, It out) {
        ranges::for_each(r, [&] (auto& v) { out = read(v, out); });
        return out;
    }
} // namespace chepp::utils

#if (defined __CDT_PARSER__) || (defined __INTELLISENSE__) || (defined Q_CREATOR_RUN) || (defined __CLANGD__) ||       \
    (defined GROK_ELLIPSIS_BUILD) || (defined __JETBRAINS_IDE__)
#define IDE 1
#else
#define IDE 0
#endif

[[noreturn]] HEDLEY_NEVER_INLINE inline void assert_failed(const char* expr, const char* file, int line) noexcept {
    fmt::println(stderr, "ASSERTION FAILED [{}:{}]: {}", file, line, expr);
    std::abort();
}

#define ASSERT(expr) \
    do { \
        if (HEDLEY_UNLIKELY(!(expr))) { \
            assert_failed(#expr, __FILE__, __LINE__); \
        } \
    } while (0)


#ifdef NDEBUG
#   define DASSERT(expr) ((void)0)
#else
#   define DASSERT(expr) ASSERT(expr)
#endif

#endif // CHEPP_HT_H
