#ifndef CHEPP_NNUE_SQR_RELU_H
#define CHEPP_NNUE_SQR_RELU_H

#include "layer.h"

#include <span>
#include <string>

namespace chepp::nnue::layers {

// out[i] = min((in[i] * in[i]) >> Shift, max(signed OutT)); negative inputs give positive outputs.
template <typename InT, Usize IS, typename OutT, int Shift>
    requires(std::is_same_v<InT, I32> && std::is_same_v<OutT, U8> && Shift >= 16 && Shift < 32)
struct SqrClippedRelu {
    using Input  = InT;
    using Output = OutT;

    static constexpr Usize size  = IS;
    static constexpr int   shift = Shift;
    static constexpr int   max   = 127;
};

template <typename>
struct is_sqr_clipped_relu : std::false_type {};

template <typename InT, Usize IS, typename OutT, int Shift>
struct is_sqr_clipped_relu<SqrClippedRelu<InT, IS, OutT, Shift>> : std::true_type {};

template <typename T>
concept IsSqrClippedRelu = is_sqr_clipped_relu<T>::value;

template <IsSqrClippedRelu Op>
struct Layer<Op> {
    virtual ~Layer() = default;

    [[nodiscard]] virtual Result<Usize> load(std::span<const U8> bytes) noexcept = 0;
    [[nodiscard]] virtual std::string   name() const noexcept                    = 0;
};

template <IsSqrClippedRelu Op>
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

struct SqrClippedReluSimdConfig {
    Usize unroll{};

    constexpr bool operator==(const SqrClippedReluSimdConfig&) const noexcept = default;
};

} // namespace chepp::nnue::layers

template <>
struct std::hash<chepp::nnue::layers::SqrClippedReluSimdConfig> {
    std::size_t operator()(const chepp::nnue::layers::SqrClippedReluSimdConfig& cfg) const noexcept {
        return cfg.unroll;
    }
};

#endif // CHEPP_NNUE_SQR_RELU_H
