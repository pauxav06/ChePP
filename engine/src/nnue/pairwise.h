#ifndef CHEPP_NNUE_PAIRWISE_H
#define CHEPP_NNUE_PAIRWISE_H

#include "layer.h"

#include <span>
#include <string>

namespace chepp::nnue::layers {

// Feature transformer activation: the input is split in two halves, each clipped to [0, Clip], and
// out[i] = (clip(in[i]) * clip(in[i + IS/2])) >> Shift for i < IS/2.
template <typename InT, Usize IS, typename OutT, int Clip, int Shift>
    requires(std::is_same_v<InT, I16> && std::is_same_v<OutT, U8> && IS % 2 == 0 && Shift <= 16 &&
             (Clip << (16 - Shift)) <= 32767 && ((Clip * Clip) >> Shift) <= 255)
struct PairwiseMul {
    using Input  = InT;
    using Output = OutT;

    static constexpr Usize input_size  = IS;
    static constexpr Usize output_size = IS / 2;
    static constexpr int   clip        = Clip;
    static constexpr int   shift       = Shift;
};

template <typename>
struct is_pairwise_mul : std::false_type {};

template <typename InT, Usize IS, typename OutT, int Clip, int Shift>
struct is_pairwise_mul<PairwiseMul<InT, IS, OutT, Clip, Shift>> : std::true_type {};

template <typename T>
concept IsPairwiseMul = is_pairwise_mul<T>::value;

template <IsPairwiseMul Op>
struct Layer<Op> {
    virtual ~Layer() = default;

    [[nodiscard]] virtual Result<Usize> load(std::span<const U8> bytes) noexcept = 0;
    [[nodiscard]] virtual std::string   name() const noexcept                    = 0;
};

template <IsPairwiseMul Op>
struct Kernel<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;

    virtual ~Kernel() = default;

    [[nodiscard]] virtual std::string name() const noexcept = 0;

    virtual void forward(const Input* in, Output* out) const noexcept = 0;

    // Extra elements the kernel may write past `output_size` in `out` (it reads no padding).
    [[nodiscard]] virtual Usize output_padding() const noexcept = 0;
};

struct PairwiseSimdConfig {
    Usize unroll{};

    constexpr bool operator==(const PairwiseSimdConfig&) const noexcept = default;
};

} // namespace chepp::nnue::layers

template <>
struct std::hash<chepp::nnue::layers::PairwiseSimdConfig> {
    std::size_t operator()(const chepp::nnue::layers::PairwiseSimdConfig& cfg) const noexcept { return cfg.unroll; }
};

#endif // CHEPP_NNUE_PAIRWISE_H
