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

    using Accum = Accumulator<FT::FeatureT, FT::n_features_v, I16, 1024>;
    using Psqt  = Accumulator<FT::FeatureT, FT::n_features_v, I32, buckets>;
    using Relu0 = ClippedRelu<I16, 1024, U8, 1>;
    using Aff0  = Affine<U8, 2 * 1024, I32, 16, I8, I32>;
    using Relu1 = ClippedRelu<I32, 16, U8, 64>;
    using Aff1  = Affine<U8, 16, I32, 32, I8, I32>;
    using Relu2 = ClippedRelu<I32, 32, U8, 64>;
    using Aff2  = Affine<U8, 32, I32, 1, I8, I32>;

    // SFNNv9-style network (see bullet-models): pairwise multiplied feature transformer, a 15 + 1 skip
    // first layer and a squared plus a plain clipped ReLU in front of the second.
    namespace v9 {
        inline constexpr Usize l1 = 1024;

        using Pairwise = PairwiseMul<I16, l1, U8, 255, 9>;
        using SqrRelu0 = SqrClippedRelu<I32, 16, U8, 19>;
    } // namespace v9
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
