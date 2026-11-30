#ifndef CHEPP_NNUE_ARCH_H
#define CHEPP_NNUE_ARCH_H

#include "accumulator.h"
#include "affine.h"
#include "feature_transformer.h"
#include "pairwise.h"
#include "relu.h"
#include "sqr_relu.h"

namespace chepp::nnue {

class KernelRegistry;

namespace arch {
    using namespace layers;

    using FT = FeatureTransformer;

    inline constexpr Usize buckets = 8;

    // SFNNv9-style network (trained with bullet-models): a pairwise multiplied feature transformer,
    // a 15 + 1 skip first layer, and a squared and a plain clipped ReLU of the 15 in front of the second
    // layer, whose 32 inputs are [squared 16][clipped 16] with the two skip slots weighted 0.
    inline constexpr Usize l1 = 1024;

    using Accum    = Accumulator<FT::FeatureT, FT::n_features_v, I16, l1>;
    using Psqt     = Accumulator<FT::FeatureT, FT::n_features_v, I32, buckets>;
    using Pairwise = PairwiseMul<I16, l1, U8, 255, 9>;
    using Aff0     = Affine<U8, l1, I32, 16, I8, I32>;
    using SqrRelu0 = SqrClippedRelu<I32, 16, U8, 19>;
    using Relu1    = ClippedRelu<I32, 16, U8, 64>;
    using Aff1     = Affine<U8, 32, I32, 32, I8, I32>;
    using Relu2    = ClippedRelu<I32, 32, U8, 64>;
    using Aff2     = Affine<U8, 32, I32, 1, I8, I32>;

    // integer scale of affine outputs (u8 activations at 127 times i8 weights at 64)
    inline constexpr I32 output_scale = 127 * 64;
    // training eval scale: output * eval_scale / output_scale is the evaluation
    inline constexpr I32 eval_scale = 160;
} // namespace arch

void register_accumulator_kernels(KernelRegistry& registry) noexcept;
void register_relu_kernels(KernelRegistry& registry) noexcept;
void register_affine_kernels(KernelRegistry& registry) noexcept;
void register_pairwise_kernels(KernelRegistry& registry) noexcept;
void register_sqr_relu_kernels(KernelRegistry& registry) noexcept;

inline void register_all_kernels(KernelRegistry& registry) noexcept {
    register_accumulator_kernels(registry);
    register_relu_kernels(registry);
    register_affine_kernels(registry);
    register_pairwise_kernels(registry);
    register_sqr_relu_kernels(registry);
}

} // namespace chepp::nnue

#endif // CHEPP_NNUE_ARCH_H
