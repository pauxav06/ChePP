#ifndef CHEPP_NNUE_ACCUMULATOR_H
#define CHEPP_NNUE_ACCUMULATOR_H

#include "layer.h"

#include <limits>
#include <span>
#include <string>

namespace chepp::nnue::layers {

// Sparse input layer: out = biases + sum(weights[i]) for each active feature index i.
// Weights are stored input-major: weights[input][output].
template <typename IdxT, Usize IS, typename T, Usize OS>
    requires(std::is_integral_v<IdxT> && std::is_unsigned_v<IdxT> && std::is_integral_v<T> &&
             std::numeric_limits<IdxT>::max() >= IS)
struct Accumulator {
    using Index = IdxT;
    using Value = T;

    static constexpr Usize input_size   = IS;
    static constexpr Usize output_size  = OS;
    static constexpr Usize weights_size = input_size * output_size;
    static constexpr Usize biases_size  = output_size;
};

template <typename>
struct is_accumulator : std::false_type {};

template <typename IdxT, Usize IS, typename T, Usize OS>
struct is_accumulator<Accumulator<IdxT, IS, T, OS>> : std::true_type {};

template <typename T>
concept IsAccumulator = is_accumulator<T>::value;

template <IsAccumulator Op>
struct Layer<Op> {
    using Value = Op::Value;

    virtual ~Layer() = default;

    [[nodiscard]] virtual tl::expected<Usize, std::string> load(std::span<const U8> bytes) noexcept = 0;
    [[nodiscard]] virtual std::string                      name() const noexcept                    = 0;
    [[nodiscard]] virtual std::span<const Value>           weights() const noexcept                 = 0;
    [[nodiscard]] virtual std::span<const Value>           biases() const noexcept                  = 0;
};

template <IsAccumulator Op>
struct Kernel<Op> {
    using Value = Op::Value;
    using Index = Op::Index;

    virtual ~Kernel() = default;

    [[nodiscard]] virtual std::string name() const noexcept = 0;

    virtual void forward(const Index* idx, Usize n_idx, Value* out) const noexcept = 0;

    virtual void forward_incremental(const Value* in,
                                     const Index* added,
                                     Usize        n_added,
                                     const Index* removed,
                                     Usize        n_removed,
                                     Value*       out) const noexcept = 0;

    // Extra elements the kernel may read/write past `output_size` in `in` / `out`.
    [[nodiscard]] virtual Usize padding() const noexcept = 0;
};

struct AccumulatorSimdConfig {
    Usize unroll{};

    constexpr bool operator==(const AccumulatorSimdConfig&) const noexcept = default;
};

} // namespace chepp::nnue::layers

template <>
struct std::hash<chepp::nnue::layers::AccumulatorSimdConfig> {
    std::size_t operator()(const chepp::nnue::layers::AccumulatorSimdConfig& cfg) const noexcept {
        return cfg.unroll;
    }
};

#endif // CHEPP_NNUE_ACCUMULATOR_H
