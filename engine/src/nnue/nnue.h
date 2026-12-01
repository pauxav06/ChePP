#ifndef CHEPP_NNUE_NNUE_H
#define CHEPP_NNUE_NNUE_H

#include "arch.h"
#include "registry.h"

#include <array>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

namespace chepp::nnue {

using namespace arch;

// in network file order; the activation layers have no bytes
struct Layers {
    LayerPtr<Accum>                     accum;
    LayerPtr<Psqt>                      psqt;
    LayerPtr<Pairwise>                  pairwise;
    std::array<LayerPtr<Aff0>, buckets> aff0;
    LayerPtr<SqrRelu0>                  sqr0;
    LayerPtr<Relu1>                     relu1;
    std::array<LayerPtr<Aff1>, buckets> aff1;
    LayerPtr<Relu2>                     relu2;
    std::array<LayerPtr<Aff2>, buckets> aff2;
};

// One kernel per layer. Kernels are immutable and shared between networks / threads.
struct Kernels {
    KernelPtr<Accum>                     accum;
    KernelPtr<Psqt>                      psqt;
    KernelPtr<Pairwise>                  pairwise;
    std::array<KernelPtr<Aff0>, buckets> aff0;
    KernelPtr<SqrRelu0>                  sqr0;
    KernelPtr<Relu1>                     relu1;
    std::array<KernelPtr<Aff1>, buckets> aff1;
    KernelPtr<Relu2>                     relu2;
    std::array<KernelPtr<Aff2>, buckets> aff2;
};

// Real inputs of every layer, recorded by a capturing network.
struct LayerSamples {
    SampleSet<FT::FeatureT>             updates; // [n_added, added..., removed...], for accum and psqt
    std::array<SampleSet<I16>, buckets> top;     // [side | ~side] accumulators, for whole-network timing
    SampleSet<I16>                      pairwise;
    std::array<SampleSet<U8>, buckets>  aff0;
    SampleSet<I32>                      act0; // sqr0 and relu1 input
    std::array<SampleSet<U8>, buckets>  aff1;
    SampleSet<I32>                      relu2;
    std::array<SampleSet<U8>, buckets>  aff2;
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
