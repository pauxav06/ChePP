#include "accumulator.h"
#include "arch.h"
#include "registry.h"

#include <hwy/base.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "accum_test.cpp"
#include <hwy/foreach_target.h>

#include <hwy/highway.h>
#include "accumulator-inl.h"

#if HWY_ONCE

#include "nnue_test_utils.h"
#include "registry-inl.h"

#include <algorithm>
#include <numeric>

namespace chepp::nnue::test {
namespace {

using S = AccumulatorSimdConfig;

using OddAccum = Accumulator<U16, 100, I16, 1000>;
using TinyAccum = Accumulator<U16, 64, I32, 3>;

template <typename Op>
void check_against_scalar(const KernelRegistry& registry) {
    using Value = Op::Value;
    using Index = Op::Index;

    const auto weights = random_values<Value>(Op::weights_size, -500, 500, 1);
    const auto biases  = random_values<Value>(Op::biases_size, -500, 500, 2);
    const auto layer   = load_layer<Op>(registry, to_bytes(weights, biases));
    ASSERT_NE(layer, nullptr);
    const auto ref = scalar_reference(registry, *layer);
    ASSERT_NE(ref, nullptr);

    std::vector<Index> features(std::min<Usize>(Op::input_size, 30));
    std::iota(features.begin(), features.end(), Index{0});
    std::shuffle(features.begin(), features.end(), std::mt19937{42});
    features.back() = static_cast<Index>(Op::input_size - 1);
    const std::vector<Index> added{features.begin(), features.begin() + 3};
    const std::vector<Index> removed{features.begin() + 3, features.begin() + 5};

    std::vector<Value> expected(Op::output_size);
    ref->forward(features.data(), features.size(), expected.data());
    std::vector<Value> expected_inc(Op::output_size);
    ref->forward_incremental(
        expected.data(), added.data(), added.size(), removed.data(), removed.size(), expected_inc.data());

    KernelCounter counter{};
    registry.visit_kernels(*layer, [&](const Kernel<Op>& kernel) {
        counter(kernel);
        SCOPED_TRACE(kernel.name());

        SimdBuffer<Value> out(Op::output_size + kernel.padding());
        std::fill(out.begin(), out.end(), Value{77});
        kernel.forward(features.data(), features.size(), out.data());
        ASSERT_TRUE(std::equal(expected.begin(), expected.end(), out.begin()));

        SimdBuffer<Value> in(Op::output_size + kernel.padding());
        std::fill(in.begin(), in.end(), Value{-3});
        std::copy(expected.begin(), expected.end(), in.begin());
        SimdBuffer<Value> out_inc(Op::output_size + kernel.padding());
        kernel.forward_incremental(
            in.data(), added.data(), added.size(), removed.data(), removed.size(), out_inc.data());
        ASSERT_TRUE(std::equal(expected_inc.begin(), expected_inc.end(), out_inc.begin()));

        kernel.forward(features.data(), 0, out.data());
        ASSERT_TRUE(std::equal(biases.begin(), biases.end(), out.begin()));
    });
    EXPECT_GT(counter.total, 1u);
    if (dispatch_target() != HWY_SCALAR) {
        EXPECT_GT(counter.simd, 0u);
    }
}

TEST(Accumulator, ArchKernelsMatchScalar) {
    KernelRegistry registry{};
    register_accumulator_kernels(registry);
    check_against_scalar<arch::Accum>(registry);
    check_against_scalar<arch::Psqt>(registry);
}

TEST(Accumulator, EdgeShapesMatchScalar) {
    KernelRegistry registry{};
    registry.register_kernels<OddAccum, scalar_config, S{1}, S{3}, S{4}, S{32}>();
    registry.register_kernels<TinyAccum, scalar_config, S{1}, S{2}>();
    check_against_scalar<OddAccum>(registry);
    check_against_scalar<TinyAccum>(registry);
}

TEST(Accumulator, DefaultKernelIsFirstConfig) {
    KernelRegistry registry{};
    registry.register_kernels<OddAccum, S{4}, scalar_config>();
    const auto layer = load_layer<OddAccum>(
        registry,
        to_bytes(std::vector<I16>(OddAccum::weights_size), std::vector<I16>(OddAccum::biases_size)));
    ASSERT_NE(layer, nullptr);
    const auto kernel = registry.make_default_kernel(*layer);
    ASSERT_NE(kernel, nullptr);
    if (dispatch_target() != HWY_SCALAR) {
        EXPECT_NE(kernel->name().find("unroll=4"), std::string::npos) << kernel->name();
    }
}

TEST(Accumulator, LoadRejectsShortInput) {
    KernelRegistry registry{};
    register_accumulator_kernels(registry);
    auto layer = registry.make_layer<arch::Psqt>();
    ASSERT_NE(layer, nullptr);
    const std::vector<U8> bytes(10);
    const auto            res = layer->load(bytes);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code, Errc::TruncatedNetwork);
}

TEST(Accumulator, BestKernelIsReturned) {
    KernelRegistry registry{};
    registry.register_kernels<TinyAccum, scalar_config, S{1}>();
    const auto layer = load_layer<TinyAccum>(
        registry, to_bytes(std::vector<I32>(TinyAccum::weights_size), std::vector<I32>(TinyAccum::biases_size)));
    ASSERT_NE(layer, nullptr);
    EXPECT_NE(registry.make_best_kernel(*layer, std::stop_token{}), nullptr);

    std::stop_source stop{};
    stop.request_stop();
    EXPECT_EQ(registry.make_best_kernel(*layer, stop.get_token()), nullptr);
}

} // namespace
} // namespace chepp::nnue::test

#endif // HWY_ONCE
