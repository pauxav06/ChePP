#include "affine.tpp"

#include "macros.h"
#include "matrix.h"
#include "mdspan.h"

#include <hwy/aligned_allocator.h>

#include <bit>
#include <cstring>
#include <tuple>
#include <utility>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(CHEPP_AFFINE_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CHEPP_AFFINE_INL_H_
#undef CHEPP_AFFINE_INL_H_
#else
#define CHEPP_AFFINE_INL_H_
#endif

#include <hwy/highway.h>
#include "layer-inl.h"

HWY_BEFORE_NAMESPACE();
namespace chepp::nnue::layers::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

template <IsAffine Op, ScalarConfig cfg>
struct KernelDef<Op, cfg> final : Kernel<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;
    using Weight = Op::Weight;
    using Bias   = Op::Bias;

    using WeightsExt = md::extents<Usize, Op::output_size, Op::input_size>;
    using Weights    = md::mdspan<const Weight, WeightsExt>;

    explicit KernelDef(const Layer<Op>& l) noexcept
        : m_weights_data(l.weights().begin(), l.weights().end()), m_biases_data(l.biases().begin(), l.biases().end()),
          m_weights(m_weights_data.data()) {}

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("scalar,target={}", hwy::TargetName(HWY_TARGET));
    }

    [[nodiscard]] Usize input_padding() const noexcept override { return 0; }
    [[nodiscard]] Usize output_padding() const noexcept override { return 0; }

    void forward(const Input* const HWY_RESTRICT in, Output* const HWY_RESTRICT out) const noexcept override {
        for (Usize row = 0; row < Op::output_size; ++row) {
            Output acc = 0;
            for (Usize col = 0; col < Op::input_size; ++col) {
                acc += static_cast<Output>(MD_ACCESS(m_weights, row, col)) * static_cast<Output>(in[col]);
            }
            out[row] = acc + static_cast<Output>(m_biases_data[row]);
        }
    }

  private:
    hwy::AlignedVector<Weight> m_weights_data;
    hwy::AlignedVector<Bias>   m_biases_data;
    Weights                    m_weights;
};

#if HWY_TARGET != HWY_SCALAR

template <typename Op>
concept IsU8I8Affine = IsAffine<Op> && std::is_same_v<std::tuple<typename Op::Input, typename Op::Output, typename Op::Weight, typename Op::Bias>,
                                                     std::tuple<U8, I32, I8, I32>>;

// acc += dot4(a, b) per 32-bit lane, a: u8, b: i8
template <AffineOperation operation, class Dout, class Vin, class Vw, class Vout>
HWY_INLINE Vout affine_dot(const Dout dout, const Vin a, const Vw b, const Vout acc) noexcept {
    if constexpr (operation == AffineOperation::SumOfMulQuadAdd) {
        return hn::SumOfMulQuadAccumulate(dout, a, b, acc);
    } else {
        using Dhalf      = hn::RepartitionToNarrow<Dout>;
        const auto sum0 = hn::SatWidenMulPairwiseAdd(Dhalf(), a, b);
        const Vout sum1 = hn::WidenMulPairwiseAdd(dout, sum0, hn::Set(Dhalf(), 1));
        return hn::Add(acc, sum1);
    }
}

inline void advise_hugepages([[maybe_unused]] void* ptr, [[maybe_unused]] const Usize bytes) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    madvise(ptr, bytes, MADV_HUGEPAGE);
#endif
}

// Column major: each output lane accumulates one output; inputs are broadcast 4 bytes (one i32) at a time.
template <IsU8I8Affine Op, AffineSimdColMaj cfg>
    requires(is_power_of_two(cfg.unroll) && cfg.unroll <= 32)
struct KernelDef<Op, cfg> final : Kernel<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;
    using Weight = Op::Weight;
    using Bias   = Op::Bias;

    static constexpr Usize unroll{cfg.unroll};
    static constexpr Usize pack{sizeof(Output) / sizeof(Input)};

    using Dw      = hn::ScalableTag<Weight>;
    using Din     = hn::ScalableTag<Input>;
    using Dpacked = hn::RepartitionToWideX2<Din>;
    using Dout    = hn::ScalableTag<Output>;
    using Vout    = hn::VFromD<Dout>;
    using Packed  = hn::TFromD<Dpacked>;

    HWY_STATIC_CONSTEXPR Usize input_lanes{hn::Lanes(Din())};
    HWY_STATIC_CONSTEXPR Usize output_lanes{hn::Lanes(Dout())};
    HWY_STATIC_CONSTEXPR Usize weight_lanes{hn::Lanes(Dw())};
    static constexpr Usize     padded_input_size{pad_up(Op::input_size, pack * unroll)};
    static constexpr Usize     m_input_padding{padded_input_size - Op::input_size};
    static constexpr Usize     chunks{padded_input_size / (pack * unroll)};
    HWY_STATIC_CONSTEXPR Usize padded_output_size{pad_up(Op::output_size, output_lanes)};
    HWY_STATIC_CONSTEXPR Usize m_output_padding{padded_output_size - Op::output_size};
    HWY_STATIC_CONSTEXPR Usize blocks{padded_output_size / output_lanes};

    // [block][chunk][unroll][weight lane]
    using WeightsExt =
        md::extents<Usize, HWY_CONSTEXPR_EXT(blocks), chunks, unroll, HWY_CONSTEXPR_EXT(hn::Lanes(Dw()))>;
    using Weights = md::mdspan<const Weight, WeightsExt>;
    // [block][output lane]
    using BiasesExt = md::extents<Usize, HWY_CONSTEXPR_EXT(blocks), HWY_CONSTEXPR_EXT(output_lanes)>;
    using Biases    = md::mdspan<const Bias, BiasesExt>;

    using InputExt  = md::extents<Usize, chunks, unroll, pack>;
    using OutputExt = BiasesExt;

    static constexpr InputExt       input_ext{};
    HWY_STATIC_CONSTEXPR OutputExt  output_ext{blocks, output_lanes};
    HWY_STATIC_CONSTEXPR WeightsExt weights_ext{blocks, chunks, unroll, weight_lanes};

    explicit KernelDef(const Layer<Op>& l) noexcept
        : m_weights_data(padded_input_size * padded_output_size), m_biases_data(padded_output_size),
          m_weights(m_weights_data.data(), weights_ext), m_biases(m_biases_data.data(), output_ext) {
        const matrix::MatrixView w{l.weights().data(), Op::output_size, Op::input_size};
        const auto               w_t0 = pad(w, m_output_padding, m_input_padding);
        const auto               w_t1 = tile_cols(w_t0, pack);
        const auto               w_t2 = tile_cols(w_t1, input_lanes);

        const matrix::MatrixView b{l.biases().data(), Op::output_size, 1};

        materialize(w_t2, m_weights_data.data());
        materialize(pad(b, m_output_padding, 0), m_biases_data.data());

        advise_hugepages(m_weights_data.data(), m_weights_data.size() * sizeof(Weight));
    }

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("simd-column-major,target={},unroll={},operation={}",
                           hwy::TargetName(HWY_TARGET),
                           unroll,
                           cfg.operation == AffineOperation::SumOfMulQuadAdd ? "SumOfMulQuad" : "MulPairwise");
    }

    [[nodiscard]] Usize input_padding() const noexcept override { return m_input_padding; }
    [[nodiscard]] Usize output_padding() const noexcept override { return m_output_padding; }

    void forward(const Input* const HWY_RESTRICT in_ptr, Output* const HWY_RESTRICT out_ptr) const noexcept override {
        md::mdspan<const Input, InputExt> in{in_ptr, input_ext};
        md::mdspan<Output, OutputExt>     out{out_ptr, output_ext};

        DECLARE_REG_BANK(unroll, Vout)
        for (Usize b = 0; b < m_weights.extent(0); ++b) {
            for (Usize u = 0; u < unroll; ++u) {
                *regs[u] = hn::Zero(Dout());
            }
            *regs[0] = hn::Load(Dout(), &MD_ACCESS(m_biases, b, 0));
            for (Usize c = 0; c < chunks; ++c) {
                for (Usize u = 0; u < unroll; ++u) {
                    Packed packed{0};
                    std::memcpy(&packed, &MD_ACCESS(in, c, u, 0), sizeof(Packed));
                    const auto broadcast = hn::BitCast(Din(), hn::Set(Dpacked(), packed));
                    const auto w         = hn::Load(Dw(), &MD_ACCESS(m_weights, b, c, u, 0));
                    *regs[u]             = affine_dot<cfg.operation>(Dout(), broadcast, w, *regs[u]);
                }
            }
            tree_reduce<0>(regs);
            hn::Store(*regs[0], Dout(), &MD_ACCESS(out, b, 0));
        }
    }

  private:
    template <Usize Level, class V, Usize N>
    HWY_INLINE static void tree_reduce(std::span<V*, N> regs) noexcept {
        if constexpr (N > 1) {
            constexpr Usize off  = Usize{1} << Level;
            constexpr Usize step = 2 * off;
            for (Usize j = 0; j + off < N; j += step) {
                *regs[j] = hn::Add(*regs[j], *regs[j + off]);
            }
            if constexpr (step < N) {
                tree_reduce<Level + 1>(regs);
            }
        }
    }

    hwy::AlignedVector<Weight> m_weights_data;
    hwy::AlignedVector<Bias>   m_biases_data;
    Weights                    m_weights;
    Biases                     m_biases;
};

// Row major: `unroll` outputs at a time, each a full-width dot product reduced at the end.
template <IsU8I8Affine Op, AffineSimdRowMaj cfg>
    requires(is_power_of_two(cfg.unroll) && cfg.unroll <= 32)
struct KernelDef<Op, cfg> final : Kernel<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;
    using Weight = Op::Weight;
    using Bias   = Op::Bias;

    static constexpr Usize unroll{cfg.unroll};

    using Dw   = hn::ScalableTag<Weight>;
    using Din  = hn::ScalableTag<Input>;
    using Dout = hn::ScalableTag<Output>;
    using Vout = hn::VFromD<Dout>;

    HWY_STATIC_CONSTEXPR Usize input_lanes{hn::Lanes(Din())};
    HWY_STATIC_CONSTEXPR Usize weight_lanes{hn::Lanes(Dw())};
    HWY_STATIC_CONSTEXPR Usize padded_input_size{pad_up(Op::input_size, input_lanes)};
    HWY_STATIC_CONSTEXPR Usize m_input_padding{padded_input_size - Op::input_size};
    HWY_STATIC_CONSTEXPR Usize chunks{padded_input_size / input_lanes};
    static constexpr Usize     padded_output_size{pad_up(Op::output_size, unroll)};
    static constexpr Usize     m_output_padding{padded_output_size - Op::output_size};
    static constexpr Usize     blocks{padded_output_size / unroll};

    // [block][chunk][unroll][weight lane]
    using WeightsExt = md::extents<Usize, blocks, HWY_CONSTEXPR_EXT(chunks), unroll, HWY_CONSTEXPR_EXT(hn::Lanes(Dw()))>;
    using Weights    = md::mdspan<const Weight, WeightsExt>;
    using BiasesExt  = md::extents<Usize, blocks, unroll>;
    using Biases     = md::mdspan<const Bias, BiasesExt>;

    using InputExt  = md::extents<Usize, HWY_CONSTEXPR_EXT(chunks), HWY_CONSTEXPR_EXT(input_lanes)>;
    using OutputExt = BiasesExt;

    HWY_STATIC_CONSTEXPR InputExt   input_ext{chunks, input_lanes};
    static constexpr OutputExt      output_ext{};
    HWY_STATIC_CONSTEXPR WeightsExt weights_ext{blocks, chunks, unroll, weight_lanes};

    explicit KernelDef(const Layer<Op>& l) noexcept
        : m_weights_data(padded_input_size * padded_output_size), m_biases_data(padded_output_size),
          m_weights(m_weights_data.data(), weights_ext), m_biases(m_biases_data.data(), output_ext) {
        const matrix::MatrixView w{l.weights().data(), Op::output_size, Op::input_size};
        const auto               w_t0 = pad(w, m_output_padding, m_input_padding);
        const auto               w_t1 = tile_cols(w_t0, input_lanes);
        const auto               w_t2 = hsplit(w_t1, blocks);

        const matrix::MatrixView b{l.biases().data(), Op::output_size, 1};

        materialize(w_t2, m_weights_data.data());
        materialize(pad(b, m_output_padding, 0), m_biases_data.data());
    }

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("simd-row-major,target={},unroll={},operation={}",
                           hwy::TargetName(HWY_TARGET),
                           unroll,
                           cfg.operation == AffineOperation::SumOfMulQuadAdd ? "SumOfMulQuad" : "MulPairwise");
    }

    [[nodiscard]] Usize input_padding() const noexcept override { return m_input_padding; }
    [[nodiscard]] Usize output_padding() const noexcept override { return m_output_padding; }

    void forward(const Input* const HWY_RESTRICT in_ptr, Output* const HWY_RESTRICT out_ptr) const noexcept override {
        md::mdspan<const Input, InputExt> in{in_ptr, input_ext};
        md::mdspan<Output, OutputExt>     out{out_ptr, output_ext};

        DECLARE_REG_BANK(unroll, Vout)
        for (Usize b = 0; b < blocks; ++b) {
            for (Usize u = 0; u < unroll; ++u) {
                *regs[u] = hn::Zero(Dout());
            }
            for (Usize c = 0; c < m_weights.extent(1); ++c) {
                const auto x = hn::Load(Din(), &MD_ACCESS(in, c, 0));
                for (Usize u = 0; u < unroll; ++u) {
                    const auto w = hn::Load(Dw(), &MD_ACCESS(m_weights, b, c, u, 0));
                    *regs[u]     = affine_dot<cfg.operation>(Dout(), x, w, *regs[u]);
                }
            }
            for (Usize u = 0; u < unroll; ++u) {
                MD_ACCESS(out, b, u) = hn::ReduceSum(Dout(), *regs[u]) + MD_ACCESS(m_biases, b, u);
            }
        }
    }

  private:
    hwy::AlignedVector<Weight> m_weights_data;
    hwy::AlignedVector<Bias>   m_biases_data;
    Weights                    m_weights;
    Biases                     m_biases;
};

#if !HWY_HAVE_SCALABLE

// Input read as 4-byte chunks; for each vector of chunks the non-zero ones are found as a bitmask and
// walked lowest bit first, each broadcast against that chunk's weights for every output. Weights are
// chunk major so a chunk's weights for all outputs are contiguous. Needs the lane count at compile
// time (bitmask of one vector), hence not on scalable targets.
template <IsU8I8Affine Op, AffineSimdSparse cfg>
    requires(is_power_of_two(cfg.unroll) && cfg.unroll <= 8)
struct KernelDef<Op, cfg> final : Kernel<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;
    using Weight = Op::Weight;
    using Bias   = Op::Bias;

    static constexpr Usize unroll{cfg.unroll};
    static constexpr Usize pack{sizeof(Output) / sizeof(Input)};

    using Dw      = hn::ScalableTag<Weight>;
    using Din     = hn::ScalableTag<Input>;
    using Dpacked = hn::RepartitionToWideX2<Din>;
    using Dout    = hn::ScalableTag<Output>;
    using Vout    = hn::VFromD<Dout>;
    using Packed  = hn::TFromD<Dpacked>;

    HWY_STATIC_CONSTEXPR Usize output_lanes{hn::Lanes(Dout())};
    HWY_STATIC_CONSTEXPR Usize weight_lanes{hn::Lanes(Dw())};
    HWY_STATIC_CONSTEXPR Usize packed_lanes{hn::Lanes(Dpacked())};
    HWY_STATIC_CONSTEXPR Usize padded_input_size{pad_up(Op::input_size, pack * packed_lanes)};
    HWY_STATIC_CONSTEXPR Usize m_input_padding{padded_input_size - Op::input_size};
    HWY_STATIC_CONSTEXPR Usize chunks{padded_input_size / pack};
    HWY_STATIC_CONSTEXPR Usize padded_output_size{pad_up(Op::output_size, output_lanes)};
    HWY_STATIC_CONSTEXPR Usize m_output_padding{padded_output_size - Op::output_size};
    HWY_STATIC_CONSTEXPR Usize blocks{padded_output_size / output_lanes};

    explicit KernelDef(const Layer<Op>& l) noexcept
        : m_weights_data(chunks * blocks * weight_lanes), m_biases_data(padded_output_size) {
        // [chunk][block][output lane][byte of the chunk]
        const auto w = l.weights();
        for (Usize o = 0; o < Op::output_size; ++o) {
            for (Usize i = 0; i < Op::input_size; ++i) {
                const Usize chunk = i / pack;
                const Usize block = o / output_lanes;
                m_weights_data[(chunk * blocks + block) * weight_lanes + (o % output_lanes) * pack + i % pack] =
                    w[o * Op::input_size + i];
            }
        }
        std::copy_n(l.biases().begin(), Op::output_size, m_biases_data.begin());
        advise_hugepages(m_weights_data.data(), m_weights_data.size() * sizeof(Weight));
    }

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("simd-sparse,target={},unroll={},operation={}",
                           hwy::TargetName(HWY_TARGET),
                           unroll,
                           cfg.operation == AffineOperation::SumOfMulQuadAdd ? "SumOfMulQuad" : "MulPairwise");
    }

    [[nodiscard]] Usize input_padding() const noexcept override { return m_input_padding; }
    [[nodiscard]] Usize output_padding() const noexcept override { return m_output_padding; }

    void forward(const Input* const HWY_RESTRICT in, Output* const HWY_RESTRICT out) const noexcept override {
        static_assert(packed_lanes <= 64, "one vector of chunks must fit a 64-bit mask");
        const Dpacked dp;

        // indexed by compile time constants only, so the accumulators stay in registers
        DECLARE_REG_BANK(unroll * blocks, Vout)
        for (Usize r = 0; r < unroll * blocks; ++r) {
            *regs[r] = hn::Zero(Dout());
        }

        for (Usize c = 0; c < chunks; c += packed_lanes) {
            const auto values = hn::BitCast(dp, hn::Load(Din(), in + c * pack));
            uint64_t   bits   = hn::BitsFromMask(dp, hn::Ne(values, hn::Zero(dp)));
            while (bits != 0) {
                take_all(regs, in, c, bits, std::make_index_sequence<unroll>{});
            }
        }

        for (Usize b = 0; b < blocks; ++b) {
            for (Usize u = 1; u < unroll; ++u) {
                *regs[b] = hn::Add(*regs[b], *regs[u * blocks + b]);
            }
            hn::Store(hn::Add(*regs[b], hn::Load(Dout(), m_biases_data.data() + b * output_lanes)),
                      Dout(),
                      out + b * output_lanes);
        }
    }

  private:
    // the lowest remaining chunk of `bits` into accumulator set U; false once none is left
    template <Usize U>
    HWY_INLINE bool take(const std::span<Vout*, unroll * blocks> regs,
                         const Input* const HWY_RESTRICT in,
                         const Usize                     base,
                         uint64_t&                       bits) const noexcept {
        if (bits == 0) return false;
        const Usize chunk = base + static_cast<Usize>(std::countr_zero(bits));
        bits &= bits - 1;

        Packed packed{0};
        std::memcpy(&packed, in + chunk * pack, sizeof(Packed));
        const auto          broadcast = hn::BitCast(Din(), hn::Set(Dpacked(), packed));
        const Weight* const w         = m_weights_data.data() + chunk * blocks * weight_lanes;
        for (Usize b = 0; b < blocks; ++b) {
            *regs[U * blocks + b] =
                affine_dot<cfg.operation>(Dout(), broadcast, hn::Load(Dw(), w + b * weight_lanes), *regs[U * blocks + b]);
        }
        return true;
    }

    template <Usize... U>
    HWY_INLINE void take_all(const std::span<Vout*, unroll * blocks> regs,
                             const Input* const HWY_RESTRICT in,
                             const Usize                     base,
                             uint64_t&                       bits,
                             std::index_sequence<U...>) const noexcept {
        (take<U>(regs, in, base, bits) && ...);
    }

    hwy::AlignedVector<Weight> m_weights_data;
    hwy::AlignedVector<Bias>   m_biases_data;
};

#endif // !HWY_HAVE_SCALABLE

#endif // HWY_TARGET != HWY_SCALAR

} // namespace chepp::nnue::layers::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#endif
