#ifndef CHEPP_NNUE_AFFINE_H
#define CHEPP_NNUE_AFFINE_H

#include "layer.h"

#include <span>
#include <string>

namespace chepp::nnue::layers {

// Dense layer: out = W * in + b. Weights are stored output-major: weights[output][input].
template <typename InT, Usize IS, typename OutT, Usize OS, typename WT, typename BT>
struct Affine {
    using Input  = InT;
    using Output = OutT;
    using Weight = WT;
    using Bias   = BT;

    static constexpr Usize input_size   = IS;
    static constexpr Usize output_size  = OS;
    static constexpr Usize weights_size = input_size * output_size;
    static constexpr Usize biases_size  = output_size;
};

template <typename>
struct is_affine : std::false_type {};

template <typename InT, Usize IS, typename OutT, Usize OS, typename WT, typename BT>
struct is_affine<Affine<InT, IS, OutT, OS, WT, BT>> : std::true_type {};

template <typename T>
concept IsAffine = is_affine<T>::value;

template <IsAffine Op>
struct Layer<Op> {
    using Weight = Op::Weight;
    using Bias   = Op::Bias;

    virtual ~Layer() = default;

    [[nodiscard]] virtual Result<Usize> load(std::span<const U8> bytes) noexcept = 0;
    [[nodiscard]] virtual std::string                      name() const noexcept                    = 0;
    [[nodiscard]] virtual std::span<const Weight>          weights() const noexcept                 = 0;
    [[nodiscard]] virtual std::span<const Bias>            biases() const noexcept                  = 0;
};

template <IsAffine Op>
struct Kernel<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;

    virtual ~Kernel() = default;

    [[nodiscard]] virtual std::string name() const noexcept = 0;

    virtual void forward(const Input* in, Output* out) const noexcept = 0;

    // Extra elements the kernel may read past `input_size` in `in` (their value is irrelevant,
    // the matching weights are zero), and write past `output_size` in `out`.
    [[nodiscard]] virtual Usize input_padding() const noexcept  = 0;
    [[nodiscard]] virtual Usize output_padding() const noexcept = 0;
};

enum class AffineOperation { SumOfMulQuadAdd, MulPairwiseAdd };

// Each SIMD lane accumulates one output; the input is broadcast 4 bytes at a time.
struct AffineSimdColMaj {
    Usize           unroll{};
    AffineOperation operation{};

    constexpr bool operator==(const AffineSimdColMaj&) const noexcept = default;
};

// Each output is a full-width dot product, reduced at the end.
struct AffineSimdRowMaj {
    Usize           unroll{};
    AffineOperation operation{};

    constexpr bool operator==(const AffineSimdRowMaj&) const noexcept = default;
};

// Only the non-zero 4-byte input chunks are multiplied; meant for the mostly zero outputs of
// clipped activations.
struct AffineSimdSparse {
    Usize           unroll{};
    AffineOperation operation{};

    constexpr bool operator==(const AffineSimdSparse&) const noexcept = default;
};

} // namespace chepp::nnue::layers

template <>
struct std::hash<chepp::nnue::layers::AffineSimdSparse> {
    std::size_t operator()(const chepp::nnue::layers::AffineSimdSparse& cfg) const noexcept {
        return cfg.unroll * 2 + static_cast<std::size_t>(cfg.operation);
    }
};

template <>
struct std::hash<chepp::nnue::layers::AffineSimdColMaj> {
    std::size_t operator()(const chepp::nnue::layers::AffineSimdColMaj& cfg) const noexcept {
        return cfg.unroll * 2 + static_cast<std::size_t>(cfg.operation);
    }
};

template <>
struct std::hash<chepp::nnue::layers::AffineSimdRowMaj> {
    std::size_t operator()(const chepp::nnue::layers::AffineSimdRowMaj& cfg) const noexcept {
        return cfg.unroll * 2 + static_cast<std::size_t>(cfg.operation);
    }
};

#endif // CHEPP_NNUE_AFFINE_H
