#include "accumulator.tpp"

#include "macros.h"
#include "matrix.h"
#include "mdspan.h"

#include <hwy/aligned_allocator.h>
#include <hwy/cache_control.h>

#include <cstring>

#if defined(CHEPP_ACCUM_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CHEPP_ACCUM_INL_H_
#undef CHEPP_ACCUM_INL_H_
#else
#define CHEPP_ACCUM_INL_H_
#endif

#include <hwy/highway.h>
#include "layer-inl.h"

HWY_BEFORE_NAMESPACE();
namespace chepp::nnue::layers::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

template <IsAccumulator Op, ScalarConfig cfg>
struct KernelDef<Op, cfg> final : Kernel<Op> {
    using Index = Op::Index;
    using Value = Op::Value;

    using WeightsExt = md::extents<Usize, Op::input_size, Op::output_size>;
    using Weights    = md::mdspan<const Value, WeightsExt>;

    explicit KernelDef(const Layer<Op>& l) noexcept
        : m_weights_data(l.weights().begin(), l.weights().end()), m_biases_data(l.biases().begin(), l.biases().end()),
          m_weights(m_weights_data.data()) {}

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("scalar,target={}", hwy::TargetName(HWY_TARGET));
    }

    [[nodiscard]] Usize padding() const noexcept override { return 0; }

    void forward(const Index* const HWY_RESTRICT idx,
                 const Usize                     n_idx,
                 Value* const HWY_RESTRICT       out) const noexcept override {
        std::memcpy(out, m_biases_data.data(), Op::output_size * sizeof(Value));
        for (Usize i = 0; i < n_idx; ++i) {
            for (Usize j = 0; j < Op::output_size; ++j) {
                out[j] += MD_ACCESS(m_weights, idx[i], j);
            }
        }
    }

    void forward_incremental(const Value* const HWY_RESTRICT in,
                             const Index* const HWY_RESTRICT added,
                             const Usize                     n_added,
                             const Index* const HWY_RESTRICT removed,
                             const Usize                     n_removed,
                             Value* const HWY_RESTRICT       out) const noexcept override {
        std::memcpy(out, in, Op::output_size * sizeof(Value));
        for (Usize i = 0; i < n_added; ++i) {
            for (Usize j = 0; j < Op::output_size; ++j) {
                out[j] += MD_ACCESS(m_weights, added[i], j);
            }
        }
        for (Usize i = 0; i < n_removed; ++i) {
            for (Usize j = 0; j < Op::output_size; ++j) {
                out[j] -= MD_ACCESS(m_weights, removed[i], j);
            }
        }
    }

  private:
    hwy::AlignedVector<Value> m_weights_data;
    hwy::AlignedVector<Value> m_biases_data;
    Weights                   m_weights;
};

#if HWY_TARGET != HWY_SCALAR

template <IsAccumulator Op, AccumulatorSimdConfig cfg>
    requires(cfg.unroll >= 1 && cfg.unroll <= 32)
struct KernelDef<Op, cfg> final : Kernel<Op> {
    using Index = Op::Index;
    using Value = Op::Value;

    static constexpr Usize input_size  = Op::input_size;
    static constexpr Usize output_size = Op::output_size;
    static constexpr Usize unroll      = cfg.unroll;

    using D   = hn::ScalableTag<Value>;
    using Vec = hn::VFromD<D>;

    HWY_STATIC_CONSTEXPR Usize lanes{hn::Lanes(D())};
    HWY_STATIC_CONSTEXPR Usize padded_output_size{pad_up(output_size, lanes * unroll)};
    HWY_STATIC_CONSTEXPR Usize output_padding{padded_output_size - output_size};
    HWY_STATIC_CONSTEXPR Usize chunks{padded_output_size / (lanes * unroll)};

    // [chunk][unroll][lane]
    using RowExt     = md::extents<Usize, HWY_CONSTEXPR_EXT(chunks), unroll, HWY_CONSTEXPR_EXT(lanes)>;
    using OutputSpan = md::mdspan<Value, RowExt>;
    using InputSpan  = md::mdspan<const Value, RowExt>;
    using BiasesSpan = md::mdspan<const Value, RowExt>;
    HWY_STATIC_CONSTEXPR RowExt row_ext{chunks, unroll, lanes};

    // [input][chunk][unroll][lane]
    using WeightsExt = md::extents<Usize, input_size, HWY_CONSTEXPR_EXT(chunks), unroll, HWY_CONSTEXPR_EXT(lanes)>;
    using Weights    = md::mdspan<const Value, WeightsExt>;
    HWY_STATIC_CONSTEXPR WeightsExt weights_ext{input_size, chunks, unroll, lanes};

    explicit KernelDef(const Layer<Op>& l) noexcept
        : m_weights_data(padded_output_size * input_size), m_biases_data(padded_output_size),
          m_weights(m_weights_data.data(), weights_ext), m_biases(m_biases_data.data(), row_ext) {
        const matrix::MatrixView w{l.weights().data(), input_size, output_size};
        const matrix::MatrixView b{l.biases().data(), 1, output_size};
        materialize(pad(w, 0, output_padding), m_weights_data.data());
        materialize(pad(b, 0, output_padding), m_biases_data.data());
    }

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("simd,target={},unroll={}", hwy::TargetName(HWY_TARGET), unroll);
    }

    [[nodiscard]] Usize padding() const noexcept override { return output_padding; }

    void forward(const Index* const HWY_RESTRICT idx,
                 const Usize                     n_idx,
                 Value* const HWY_RESTRICT       out_ptr) const noexcept override {
        OutputSpan out{out_ptr, row_ext};

        DECLARE_REG_BANK(unroll, Vec)

        for (Usize c{0}; c < out.extent(0); ++c) {
            for (Usize u{0}; u < unroll; ++u) {
                *regs[u] = hn::Load(D(), &MD_ACCESS(m_biases, c, u, 0));
            }
            accumulate<true>(idx, n_idx, c, regs);
            for (Usize u{0}; u < unroll; ++u) {
                hn::Store(*regs[u], D(), &MD_ACCESS(out, c, u, 0));
            }
        }
    }

    void forward_incremental(const Value* const HWY_RESTRICT in_ptr,
                             const Index* const HWY_RESTRICT added,
                             const Usize                     n_added,
                             const Index* const HWY_RESTRICT removed,
                             const Usize                     n_removed,
                             Value* const HWY_RESTRICT       out_ptr) const noexcept override {
        InputSpan  in{in_ptr, row_ext};
        OutputSpan out{out_ptr, row_ext};

        DECLARE_REG_BANK(unroll, Vec)

        for (Usize c{0}; c < out.extent(0); ++c) {
            for (Usize u{0}; u < unroll; ++u) {
                *regs[u] = hn::Load(D(), &MD_ACCESS(in, c, u, 0));
            }
            accumulate<true>(added, n_added, c, regs);
            accumulate<false>(removed, n_removed, c, regs);
            for (Usize u{0}; u < unroll; ++u) {
                hn::Store(*regs[u], D(), &MD_ACCESS(out, c, u, 0));
            }
        }
    }

  private:
    template <bool add>
    HWY_INLINE void accumulate(const Index* const HWY_RESTRICT idx,
                               const Usize                     n_idx,
                               const Usize                     c,
                               std::span<Vec*, unroll>         regs) const noexcept {
        for (Usize i{0}; i < n_idx; ++i) {
            if (i + 1 < n_idx) {
                hwy::Prefetch(&MD_ACCESS(m_weights, idx[i + 1], c, 0, 0));
            }
            for (Usize u{0}; u < unroll; ++u) {
                const Vec w = hn::Load(D(), &MD_ACCESS(m_weights, idx[i], c, u, 0));
                if constexpr (add) {
                    *regs[u] = hn::Add(*regs[u], w);
                } else {
                    *regs[u] = hn::Sub(*regs[u], w);
                }
            }
        }
    }

    hwy::AlignedVector<Value> m_weights_data;
    hwy::AlignedVector<Value> m_biases_data;
    Weights                   m_weights;
    BiasesSpan                m_biases;
};

#endif // HWY_TARGET != HWY_SCALAR

} // namespace chepp::nnue::layers::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#endif
