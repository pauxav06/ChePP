#include "arch.h"
#include "registry.h"
#include "relu.h"

#include <hwy/base.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "relu_test.cpp"
#include <hwy/foreach_target.h>

#include <hwy/highway.h>
#include "relu-inl.h"

#if HWY_ONCE

#include "nnue_test_utils.h"
#include "registry-inl.h"

#include <algorithm>

namespace chepp::nnue::test {
namespace {

using S = ClippedReluSimdConfig;

using OddRelu16 = ClippedRelu<I16, 100, U8, 4>;
using OddRelu32 = ClippedRelu<I32, 7, U8, 64>;

template <typename Op>
void check_against_scalar(const KernelRegistry& registry) {
    using Input  = Op::Input;
    using Output = Op::Output;

    const auto layer = load_layer<Op>(registry, {});
    ASSERT_NE(layer, nullptr);
    const auto ref = scalar_reference(registry, *layer);
    ASSERT_NE(ref, nullptr);

    // covers negatives, 0..max and saturation
    auto input = random_values<Input>(Op::size, Input{-300 * Op::quantize}, Input{300 * Op::quantize}, 3);
    input[0]   = std::numeric_limits<Input>::min();
    input.back() = std::numeric_limits<Input>::max();

    std::vector<Output> expected(Op::size);
    ref->forward(input.data(), expected.data());
    EXPECT_EQ(expected[0], 0);
    EXPECT_EQ(expected.back(), Op::max);

    KernelCounter counter{};
    registry.visit_kernels(*layer, [&](const Kernel<Op>& kernel) {
        counter(kernel);
        SCOPED_TRACE(kernel.name());

        SimdBuffer<Input> in(Op::size + kernel.input_padding());
        std::fill(in.begin(), in.end(), Input{-5});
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

TEST(ClippedRelu, ArchKernelsMatchScalar) {
    KernelRegistry registry{};
    register_relu_kernels(registry);
    check_against_scalar<arch::Relu0>(registry);
    check_against_scalar<arch::Relu1>(registry);
    check_against_scalar<arch::Relu2>(registry);
}

TEST(ClippedRelu, EdgeShapesMatchScalar) {
    KernelRegistry registry{};
    registry.register_kernels<OddRelu16, scalar_config, S{1}, S{2}, S{16}>();
    registry.register_kernels<OddRelu32, scalar_config, S{1}, S{2}>();
    check_against_scalar<OddRelu16>(registry);
    check_against_scalar<OddRelu32>(registry);
}

} // namespace
} // namespace chepp::nnue::test

#endif // HWY_ONCE
