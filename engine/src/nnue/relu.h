#ifndef CHEPP_NNUE_RELU_H
#define CHEPP_NNUE_RELU_H

#include "layer.h"

#include <bit>
#include <limits>
#include <span>
#include <string>

namespace chepp::nnue::layers {

// out[i] = clamp(in[i] / Q, 0, max(signed OutT))
template <typename InT, Usize IS, typename OutT, unsigned Q>
    requires(std::is_integral_v<InT> && std::is_integral_v<OutT> && std::is_signed_v<InT> &&
             !std::is_signed_v<OutT> && sizeof(InT) >= sizeof(OutT) && is_power_of_two(Q))
struct ClippedRelu {
    using Input  = InT;
    using Output = OutT;

    static constexpr Usize size     = IS;
    static constexpr I32   quantize = Q;
    static constexpr I32   shift    = std::bit_width(Q) - 1;

    static constexpr Input min{0};
    static constexpr Input max{std::numeric_limits<std::make_signed_t<Output>>::max()};
};

template <typename>
struct is_clipped_relu : std::false_type {};

template <typename InT, Usize IS, typename OutT, unsigned Q>
struct is_clipped_relu<ClippedRelu<InT, IS, OutT, Q>> : std::true_type {};

template <typename T>
concept IsClippedRelu = is_clipped_relu<T>::value;

template <IsClippedRelu Op>
struct Layer<Op> {
    virtual ~Layer() = default;

    [[nodiscard]] virtual tl::expected<Usize, std::string> load(std::span<const U8> bytes) noexcept = 0;
    [[nodiscard]] virtual std::string                      name() const noexcept                    = 0;
};

template <IsClippedRelu Op>
struct Kernel<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;

    virtual ~Kernel() = default;

    [[nodiscard]] virtual std::string name() const noexcept = 0;

    virtual void forward(const Input* in, Output* out) const noexcept = 0;

    // Extra elements the kernel may read past `size` in `in`, and write past `size` in `out`.
    [[nodiscard]] virtual Usize input_padding() const noexcept  = 0;
    [[nodiscard]] virtual Usize output_padding() const noexcept = 0;
};

struct ClippedReluSimdConfig {
    Usize unroll{};

    constexpr bool operator==(const ClippedReluSimdConfig&) const noexcept = default;
};

} // namespace chepp::nnue::layers

template <>
struct std::hash<chepp::nnue::layers::ClippedReluSimdConfig> {
    std::size_t operator()(const chepp::nnue::layers::ClippedReluSimdConfig& cfg) const noexcept {
        return cfg.unroll;
    }
};

#endif // CHEPP_NNUE_RELU_H
