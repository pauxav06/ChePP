#include "affine.h"
#include "arch.h"
#include "registry.h"

#include <hwy/base.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "affine_test.cpp"
#include <hwy/foreach_target.h>

#include <hwy/highway.h>
#include "affine-inl.h"

#if HWY_ONCE

#include "nnue_test_utils.h"
#include "registry-inl.h"

#include <algorithm>

namespace chepp::nnue::test {
namespace {

using Op  = AffineOperation;
using Col = AffineSimdColMaj;
using Row = AffineSimdRowMaj;
using Sp  = AffineSimdSparse;

using OddAffine = Affine<U8, 50, I32, 7, I8, I32>;

// zero_chunk_pct: share of 4-byte input chunks set to zero, as after a clipped activation
template <typename Aff>
void check_against_scalar(const KernelRegistry& registry, const bool saturating_ok, const int zero_chunk_pct = 0) {
    using Input  = Aff::Input;
    using Output = Aff::Output;
    using Weight = Aff::Weight;
    using Bias   = Aff::Bias;

    // MulPairwiseAdd saturates i16 pairs: keep |2 * in * w| < 32768 so every kernel is exact.
    const Weight w_max   = saturating_ok ? Weight{127} : Weight{64};
    const Input  in_max  = saturating_ok ? Input{255} : Input{127};
    const auto   weights = random_values<Weight>(Aff::weights_size, static_cast<Weight>(-w_max), w_max, 4);
    const auto   biases  = random_values<Bias>(Aff::biases_size, -10000, 10000, 5);
    const auto   layer   = load_layer<Aff>(registry, to_bytes(weights, biases));
    ASSERT_NE(layer, nullptr);
    const auto ref = scalar_reference(registry, *layer);
    ASSERT_NE(ref, nullptr);

    auto input = random_values<Input>(Aff::input_size, Input{0}, in_max, 6);
    if (zero_chunk_pct > 0) {
        const auto keep = random_values<int>((Aff::input_size + 3) / 4, 0, 99, 7);
        for (Usize i = 0; i < Aff::input_size; ++i) {
            if (keep[i / 4] < zero_chunk_pct) input[i] = Input{0};
        }
    }
    std::vector<Output> expected(Aff::output_size);
    ref->forward(input.data(), expected.data());

    KernelCounter counter{};
    registry.visit_kernels(*layer, [&](const Kernel<Aff>& kernel) {
        counter(kernel);
        SCOPED_TRACE(kernel.name());

        SimdBuffer<Input> in(Aff::input_size + kernel.input_padding());
        std::fill(in.begin(), in.end(), Input{93});
        std::copy(input.begin(), input.end(), in.begin());
        SimdBuffer<Output> out(Aff::output_size + kernel.output_padding());
        kernel.forward(in.data(), out.data());
        ASSERT_TRUE(std::equal(expected.begin(), expected.end(), out.begin()));
    });
    EXPECT_GT(counter.total, 1u);
    if (dispatch_target() != HWY_SCALAR) {
        EXPECT_GT(counter.simd, 0u);
    }
}

TEST(Affine, ArchKernelsMatchScalar) {
    KernelRegistry registry{};
    register_affine_kernels(registry);
    check_against_scalar<arch::Aff0>(registry, false);
    check_against_scalar<arch::Aff1>(registry, false);
    check_against_scalar<arch::Aff2>(registry, false);
}

TEST(Affine, EdgeShapesMatchScalar) {
    KernelRegistry registry{};
    registry.register_kernels<OddAffine,
                              scalar_config,
                              Col{1, Op::SumOfMulQuadAdd},
                              Col{2, Op::SumOfMulQuadAdd},
                              Col{4, Op::MulPairwiseAdd},
                              Row{1, Op::SumOfMulQuadAdd},
                              Row{4, Op::SumOfMulQuadAdd},
                              Row{2, Op::MulPairwiseAdd},
                              Sp{1, Op::SumOfMulQuadAdd},
                              Sp{2, Op::SumOfMulQuadAdd},
                              Sp{4, Op::MulPairwiseAdd}>();
    check_against_scalar<OddAffine>(registry, false);
}

TEST(Affine, SparseInputsMatchScalar) {
    KernelRegistry registry{};
    register_affine_kernels(registry);
    for (const int pct : {50, 90, 100}) {
        SCOPED_TRACE(pct);
        check_against_scalar<arch::Aff0>(registry, false, pct);
    }
}

TEST(Affine, SumOfMulQuadIsExactOnFullRange) {
    KernelRegistry registry{};
    registry.register_kernels<OddAffine, scalar_config, Col{2, Op::SumOfMulQuadAdd}, Row{2, Op::SumOfMulQuadAdd}>();
    check_against_scalar<OddAffine>(registry, true);
}

} // namespace
} // namespace chepp::nnue::test

#endif // HWY_ONCE
