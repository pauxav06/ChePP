#ifndef CHEPP_NNUE_TEST_UTILS_H
#define CHEPP_NNUE_TEST_UTILS_H

#include "registry.h"

#include <gtest/gtest.h>

#include <cstring>
#include <random>
#include <vector>

namespace chepp::nnue::test {

template <typename T>
std::vector<T> random_values(const Usize n, const T lo, const T hi, const unsigned seed = 1234) {
    std::vector<T> res(n);
    fill_random(res, lo, hi, seed);
    return res;
}

template <typename W, typename B>
std::vector<U8> to_bytes(const std::vector<W>& weights, const std::vector<B>& biases) {
    std::vector<U8> res(weights.size() * sizeof(W) + biases.size() * sizeof(B));
    std::memcpy(res.data(), weights.data(), weights.size() * sizeof(W));
    std::memcpy(res.data() + weights.size() * sizeof(W), biases.data(), biases.size() * sizeof(B));
    return res;
}

template <typename Op>
LayerPtr<Op> load_layer(const KernelRegistry& registry, const std::vector<U8>& bytes) {
    auto layer = registry.make_layer<Op>();
    EXPECT_NE(layer, nullptr) << "layer not registered";
    if (layer) {
        const auto loaded = layer->load(bytes);
        EXPECT_TRUE(loaded.has_value()) << (loaded ? "" : fmt::to_string(loaded.error()));
        if (loaded) {
            EXPECT_EQ(*loaded, bytes.size());
        }
    }
    return layer;
}

template <typename Op>
KernelPtr<Op> scalar_reference(const KernelRegistry& registry, const Layer<Op>& layer) {
    auto ref = registry.make_kernel(layer, dispatch_target(), scalar_config);
    EXPECT_NE(ref, nullptr) << "no scalar kernel";
    return ref;
}

struct KernelCounter {
    Usize total{};
    Usize simd{};

    template <typename K>
    void operator()(const K& kernel) {
        ++total;
        if (!kernel.name().starts_with("scalar")) {
            ++simd;
        }
    }
};

} // namespace chepp::nnue::test

#endif // CHEPP_NNUE_TEST_UTILS_H
