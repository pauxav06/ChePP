#include "nnue.h"

#include <gtest/gtest.h>

#include <random>

namespace chepp::nnue::test {
namespace {

struct NetworkTest : ::testing::Test {
    static void SetUpTestSuite() {
        registry = std::make_unique<KernelRegistry>();
        register_all_kernels(*registry);
        auto loaded = load_embedded_layers(*registry);
        ASSERT_TRUE(loaded.has_value()) << fmt::to_string(loaded.error());
        layers = std::make_unique<Layers>(std::move(*loaded));
    }

    static void TearDownTestSuite() {
        layers.reset();
        registry.reset();
    }

    static Kernels scalar_kernels() {
        auto make = [](const auto& layer) {
            auto k = registry->make_kernel(*layer, dispatch_target(), scalar_config);
            EXPECT_NE(k, nullptr);
            return k;
        };
        Kernels k{};
        k.accum = make(layers->accum);
        k.psqt  = make(layers->psqt);
        k.pairwise = make(layers->pairwise);
        k.sqr0     = make(layers->sqr0);
        k.relu1 = make(layers->relu1);
        k.relu2 = make(layers->relu2);
        for (Usize b = 0; b < buckets; ++b) {
            k.aff0[b] = make(layers->aff0[b]);
            k.aff1[b] = make(layers->aff1[b]);
            k.aff2[b] = make(layers->aff2[b]);
        }
        return k;
    }

    static std::vector<Position> playout(const std::string& fen, const int plies, const unsigned seed) {
        Positions p{};
        EXPECT_TRUE(p.set_fen(fen).has_value());
        std::vector<Position> res{p.last()};
        std::mt19937          rng{seed};
        for (int i = 0; i < plies; ++i) {
            const auto moves = legal_moves(res.back());
            if (moves.empty()) {
                break;
            }
            Position next = res.back();
            next.do_move(moves[std::uniform_int_distribution<Usize>(0, moves.size() - 1)(rng)]);
            res.push_back(next);
        }
        return res;
    }

    static inline std::unique_ptr<KernelRegistry> registry{};
    static inline std::unique_ptr<Layers>         layers{};
};

constexpr auto kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

TEST_F(NetworkTest, DescribeListsEveryLayer) {
    const auto text = describe(*layers, make_default_kernels(*registry, *layers));
    EXPECT_NE(text.find("accum"), std::string::npos);
    EXPECT_NE(text.find("aff2[7]"), std::string::npos);
}

TEST_F(NetworkTest, StartPositionIsRoughlyBalanced) {
    Network   net{make_default_kernels(*registry, *layers)};
    Positions p{};
    ASSERT_TRUE(p.set_fen(start_fen).has_value());
    net.init(p.last());
    EXPECT_LT(std::abs(net.forward(WHITE)), 100);
}

TEST_F(NetworkTest, IncrementalUpdatesMatchRefresh) {
    for (const auto* fen : {start_fen, kiwipete}) {
        const auto positions = playout(fen, 60, 7);
        Network    incremental{make_default_kernels(*registry, *layers)};
        Network    fresh{make_default_kernels(*registry, *layers)};
        incremental.init(positions.front());
        for (Usize i = 1; i < positions.size(); ++i) {
            incremental.update(positions[i - 1], positions[i]);
            fresh.init(positions[i]);
            for (const Color side : COLORS) {
                ASSERT_EQ(incremental.forward(side), fresh.forward(side)) << "ply " << i;
            }
        }
        for (Usize i = positions.size() - 1; i > 0; --i) {
            incremental.undo();
            fresh.init(positions[i - 1]);
            ASSERT_EQ(incremental.forward(WHITE), fresh.forward(WHITE)) << "undo to ply " << i - 1;
        }
    }
}

// The refresh cache must give exactly what a network that never saw another position gives.
TEST_F(NetworkTest, RefreshCacheMatchesColdNetwork) {
    for (const unsigned seed : {1u, 2u, 3u}) {
        for (const auto* fen : {start_fen, kiwipete}) {
            const auto positions = playout(fen, 200, seed);
            Network    reused{make_default_kernels(*registry, *layers)};
            for (Usize i = 0; i < positions.size(); ++i) {
                if (i % 7 == 0) {
                    reused.init(positions[i]); // refreshes through the cache
                } else {
                    reused.update(positions[i - 1], positions[i]); // refreshes on king moves
                }
                if (i % 4 != 0) continue; // a cold network is expensive to build
                Network cold{make_default_kernels(*registry, *layers)};
                cold.init(positions[i]);
                for (const Color side : COLORS) {
                    ASSERT_EQ(reused.forward(side), cold.forward(side)) << "seed " << seed << " ply " << i;
                }
            }
        }
    }
}

TEST_F(NetworkTest, DefaultKernelsMatchScalarKernels) {
    const auto positions = playout(kiwipete, 40, 11);
    Network    simd{make_default_kernels(*registry, *layers)};
    Network    scalar{scalar_kernels()};
    for (const auto& pos : positions) {
        simd.init(pos);
        scalar.init(pos);
        for (const Color side : COLORS) {
            ASSERT_EQ(simd.forward(side), scalar.forward(side));
        }
    }
}

TEST_F(NetworkTest, LoadRejectsTruncatedFile) {
    const std::vector<U8> bytes(1000);
    const auto            res = load_layers(*registry, bytes);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code, Errc::TruncatedNetwork);
}

} // namespace
} // namespace chepp::nnue::test
