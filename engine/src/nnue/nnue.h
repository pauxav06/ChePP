#ifndef CHEPP_NNUE_NNUE_H
#define CHEPP_NNUE_NNUE_H

#include "arch.h"
#include "registry.h"

#include <array>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace chepp::nnue {

using namespace arch;

// One `Slot<Op>` per layer, in network file order; the activation layers have no bytes.
template <template <typename> class Slot>
struct PerLayer {
    Slot<Accum>                     accum;
    Slot<Psqt>                      psqt;
    Slot<Pairwise>                  pairwise;
    std::array<Slot<Aff0>, buckets> aff0;
    Slot<SqrRelu0>                  sqr0;
    Slot<Relu1>                     relu1;
    std::array<Slot<Aff1>, buckets> aff1;
    Slot<Relu2>                     relu2;
    std::array<Slot<Aff2>, buckets> aff2;
};

template <typename Op>
using SamplesOf = SampleSet<typename SampleType<Op>::type>;

using Layers = PerLayer<LayerPtr>;
// Kernels are immutable and shared between networks / threads.
using Kernels = PerLayer<KernelPtr>;

struct LayerId {
    std::string_view name;
    int              bucket; // -1 when the layer is not per bucket
};

// Calls f(id, x.layer...) for every layer of the `PerLayer`s xs, in file order.
template <typename F, typename... P>
void for_each_layer(F&& f, P&... xs) {
    const auto bucketed = [&](const std::string_view name, auto member) {
        for (Usize b = 0; b < buckets; ++b) {
            f(LayerId{name, static_cast<int>(b)}, member(xs)[b]...);
        }
    };
    f(LayerId{"accum", -1}, xs.accum...);
    f(LayerId{"psqt", -1}, xs.psqt...);
    f(LayerId{"pairwise", -1}, xs.pairwise...);
    bucketed("aff0", [](auto& x) -> auto& { return x.aff0; });
    f(LayerId{"sqr0", -1}, xs.sqr0...);
    f(LayerId{"relu1", -1}, xs.relu1...);
    bucketed("aff1", [](auto& x) -> auto& { return x.aff1; });
    f(LayerId{"relu2", -1}, xs.relu2...);
    bucketed("aff2", [](auto& x) -> auto& { return x.aff2; });
}

// Real inputs of every layer, recorded by a capturing network.
struct LayerSamples {
    PerLayer<SamplesOf>                 inputs; // accum and psqt: [n_added, added..., removed...]
    std::array<SampleSet<I16>, buckets> top;    // [side | ~side] accumulators, for whole-network timing
};

[[nodiscard]] Result<Layers> load_layers(const KernelRegistry& registry, std::span<const U8> bytes) noexcept;

[[nodiscard]] Result<Layers> load_embedded_layers(const KernelRegistry& registry) noexcept;

[[nodiscard]] Kernels make_default_kernels(const KernelRegistry& registry, const Layers& layers) noexcept;

// Benchmarks the kernels of each layer on `samples`, then keeps the tuned forward kernels only if the whole network
// is faster with them.
[[nodiscard]] std::optional<Kernels> make_best_kernels(const KernelRegistry& registry,
                                                       const Layers&         layers,
                                                       const LayerSamples&   samples,
                                                       const std::stop_token& stop_token) noexcept;

[[nodiscard]] std::string describe(const Layers& layers, const Kernels& kernels) noexcept;

class Network {
  public:
    explicit Network(Kernels kernels) noexcept;

    Network(Network&&) noexcept            = default;
    Network& operator=(Network&&) noexcept = default;

    [[nodiscard]] Usize bucket() const noexcept { return m_buckets.back(); }

    [[nodiscard]] I32 forward(Color side) noexcept;

    void dbg_uci(Color side) noexcept;

    void init(const Position& pos) noexcept;
    void update(const Position& prev, const Position& next) noexcept;
    void undo() noexcept;

    // Records layer inputs into `samples` (not thread safe); nullptr stops recording.
    void capture(LayerSamples* samples) noexcept { m_samples = samples; }

    // Evaluates bucket `b` from given accumulators `top` = [side | ~side]; for benchmarks.
    [[nodiscard]] I32 replay(const I16* top, Usize b) noexcept;

  private:
    struct Sizes {
        Usize accum{}, psqt{}, relu{}, aff{};
        Usize scratch{}; // aligned offset in m_relu for an activation moved into place afterwards
    };
    [[nodiscard]] static Sizes compute_sizes(const Kernels& k) noexcept;

    template <bool capture>
    [[nodiscard]] std::pair<I32, I32> forward_bucket(Color side, Usize bucket) noexcept;
    // Runs `kernel`, first recording its input into `samples` when capturing.
    template <bool capture, typename Op>
    static void step(const KernelPtr<Op>& kernel, SamplesOf<Op>* samples, const typename Op::Input* in,
                     typename Op::Output* out) noexcept;
    void record_update(std::span<const FT::FeatureT> added, std::span<const FT::FeatureT> removed) noexcept;
    void                              refresh(const Position& pos, Color side) noexcept;
    void                              update(const Position& prev, const Position& next, Color side) noexcept;

    [[nodiscard]] I16* accum(Usize ply, Color side) noexcept;
    [[nodiscard]] I32* psqt(Usize ply, Color side) noexcept;
    [[nodiscard]] I16* cached_accum(Color side, Square ksq) noexcept;
    [[nodiscard]] I32* cached_psqt(Color side, Square ksq) noexcept;

    static constexpr Usize stack_size = MAX_PLY + 2;

    Kernels            m_kernels;
    Sizes              m_sizes;
    Usize              m_top{0};
    std::vector<Usize> m_buckets{};
    SimdBuffer<I16>    m_accum_stack; // [ply][side][m_sizes.accum]
    SimdBuffer<I32>    m_psqt_stack;  // [ply][side][m_sizes.psqt]
    SimdBuffer<U8>     m_relu;
    SimdBuffer<I32>    m_aff;
    LayerSamples*      m_samples{nullptr};

    // Refresh cache per perspective and king square.
    SimdBuffer<I16>                                                       m_cache_accum; // [side][ksq][accum]
    SimdBuffer<I32>                                                       m_cache_psqt;  // [side][ksq][psqt]
    std::array<std::array<FeatureTransformer::PieceBoards, N_SQUARES>, N_COLORS> m_cache_boards{};
};

} // namespace chepp::nnue

#endif // CHEPP_NNUE_NNUE_H
