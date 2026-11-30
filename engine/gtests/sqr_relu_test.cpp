#include "arch.h"
#include "sqr_relu.h"
#include "registry.h"

#include <hwy/base.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "sqr_relu_test.cpp"
#include <hwy/foreach_target.h>

#include <hwy/highway.h>
#include "sqr_relu-inl.h"

#if HWY_ONCE

#include "nnue_test_utils.h"
#include "registry-inl.h"

#include <algorithm>

namespace chepp::nnue::test {
namespace {

using S = SqrClippedReluSimdConfig;

using OddSqrRelu = SqrClippedRelu<I32, 7, U8, 19>;

template <typename Op>
void check_against_scalar(const KernelRegistry& registry) {
    using Input  = Op::Input;
    using Output = Op::Output;

    const auto layer = load_layer<Op>(registry, {});
    ASSERT_NE(layer, nullptr);
    const auto ref = scalar_reference(registry, *layer);
    ASSERT_NE(ref, nullptr);

    // around the clip (|x| = 2^13 * sqrt(127 * 8) ~ 8160), negatives and the int32 extremes
    auto input = random_values<Input>(Op::size, Input{-12000}, Input{12000}, 3);
    input[0]     = std::numeric_limits<Input>::min();
    input.back() = std::numeric_limits<Input>::max();

    std::vector<Output> expected(Op::size);
    ref->forward(input.data(), expected.data());
    EXPECT_EQ(expected[0], Op::max);
    EXPECT_EQ(expected.back(), Op::max);

    KernelCounter counter{};
    registry.visit_kernels(*layer, [&](const Kernel<Op>& kernel) {
        counter(kernel);
        SCOPED_TRACE(kernel.name());

        SimdBuffer<Input> in(Op::size + kernel.input_padding());
        std::fill(in.begin(), in.end(), Input{-77777});
        std::copy(input.begin(), input.end(), in.begin());
        SimdBuffer<Output> out(Op::size + kernel.output_padding());
        kernel.forward(in.data(), out.data());
        ASSERT_TRUE(std::equal(expected.begin(), expected.end(), out.begin()));
    });
    EXPECT_GT(counter.total, 1u);
    if (dispatch_target() != HWY_SCALAR) {
        EXPECT_GT(counter.simd, 0u);
    }
}

TEST(SqrClippedRelu, ArchKernelsMatchScalar) {
    KernelRegistry registry{};
    register_sqr_relu_kernels(registry);
    check_against_scalar<arch::v9::SqrRelu0>(registry);
}

TEST(SqrClippedRelu, EdgeShapesMatchScalar) {
    KernelRegistry registry{};
    registry.register_kernels<OddSqrRelu, scalar_config, S{1}, S{2}>();
    check_against_scalar<OddSqrRelu>(registry);
}

} // namespace
} // namespace chepp::nnue::test

#endif // HWY_ONCE
