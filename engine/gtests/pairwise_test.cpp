#include "arch.h"
#include "pairwise.h"
#include "registry.h"

#include <hwy/base.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "pairwise_test.cpp"
#include <hwy/foreach_target.h>

#include <hwy/highway.h>
#include "pairwise-inl.h"

#if HWY_ONCE

#include "nnue_test_utils.h"
#include "registry-inl.h"

#include <algorithm>

namespace chepp::nnue::test {
namespace {

using S = PairwiseSimdConfig;

using SmallPairwise = PairwiseMul<I16, 256, U8, 255, 9>;

template <typename Op>
void check_against_scalar(const KernelRegistry& registry) {
    using Input  = Op::Input;
    using Output = Op::Output;

    const auto layer = load_layer<Op>(registry, {});
    ASSERT_NE(layer, nullptr);
    const auto ref = scalar_reference(registry, *layer);
    ASSERT_NE(ref, nullptr);

    // negatives, values inside the clip and above it, and the int16 extremes
    auto input = random_values<Input>(Op::input_size, Input{-400}, Input{600}, 3);
    input[0]                  = std::numeric_limits<Input>::max();
    input[Op::output_size]    = std::numeric_limits<Input>::max();
    input[1]                  = std::numeric_limits<Input>::min();
    input[Op::output_size + 2] = std::numeric_limits<Input>::min();

    std::vector<Output> expected(Op::output_size);
    ref->forward(input.data(), expected.data());
    EXPECT_EQ(expected[0], (Op::clip * Op::clip) >> Op::shift);
    EXPECT_EQ(expected[1], 0);
    EXPECT_EQ(expected[2], 0);

    KernelCounter counter{};
    registry.visit_kernels(*layer, [&](const Kernel<Op>& kernel) {
        counter(kernel);
        SCOPED_TRACE(kernel.name());

        SimdBuffer<Input> in(Op::input_size);
        std::copy(input.begin(), input.end(), in.begin());
        SimdBuffer<Output> out(Op::output_size + kernel.output_padding());
        kernel.forward(in.data(), out.data());
        ASSERT_TRUE(std::equal(expected.begin(), expected.end(), out.begin()));
    });
    EXPECT_GT(counter.total, 1u);
    if (dispatch_target() != HWY_SCALAR) {
        EXPECT_GT(counter.simd, 0u);
    }
}

TEST(PairwiseMul, ArchKernelsMatchScalar) {
    KernelRegistry registry{};
    register_pairwise_kernels(registry);
    check_against_scalar<arch::v9::Pairwise>(registry);
}

TEST(PairwiseMul, SmallShapeMatchesScalar) {
    KernelRegistry registry{};
    registry.register_kernels<SmallPairwise, scalar_config, S{1}, S{2}>();
    check_against_scalar<SmallPairwise>(registry);
}

} // namespace
} // namespace chepp::nnue::test

#endif // HWY_ONCE
