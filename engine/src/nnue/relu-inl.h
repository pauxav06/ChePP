#include "relu.tpp"

#include "macros.h"
#include "mdspan.h"

#if defined(CHEPP_RELU_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CHEPP_RELU_INL_H_
#undef CHEPP_RELU_INL_H_
#else
#define CHEPP_RELU_INL_H_
#endif

#include <hwy/highway.h>
#include "layer-inl.h"

HWY_BEFORE_NAMESPACE();
namespace chepp::nnue::layers::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

template <IsClippedRelu Op, ScalarConfig cfg>
struct KernelDef<Op, cfg> final : Kernel<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;

    explicit KernelDef(const Layer<Op>&) noexcept {}

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("scalar,target={}", hwy::TargetName(HWY_TARGET));
    }

    [[nodiscard]] Usize input_padding() const noexcept override { return 0; }
    [[nodiscard]] Usize output_padding() const noexcept override { return 0; }

    void forward(const Input* const HWY_RESTRICT in, Output* const HWY_RESTRICT out) const noexcept override {
        for (Usize i = 0; i < Op::size; ++i) {
            Input val = in[i];
            if constexpr (Op::shift != 0) {
                val /= Op::quantize;
            }
            out[i] = static_cast<Output>(std::clamp(val, Op::min, Op::max));
        }
    }
};

#if HWY_TARGET != HWY_SCALAR

// Shift, then demote with signed saturation through a tree of OrderedDemote2To
// (factor = sizeof(Input) / sizeof(Output) input vectors per output vector), then clamp at 0.
template <IsClippedRelu Op, ClippedReluSimdConfig cfg>
    requires(cfg.unroll >= 1 && cfg.unroll * (sizeof(typename Op::Input) / sizeof(typename Op::Output)) <= 32)
struct KernelDef<Op, cfg> final : Kernel<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;

    static constexpr Usize factor{sizeof(Input) / sizeof(Output)};
    static constexpr Usize unroll{cfg.unroll};

    using Din   = hn::ScalableTag<Input>;
    using Vin   = hn::VFromD<Din>;
    using Dout  = hn::ScalableTag<Output>;
    using Vout  = hn::VFromD<Dout>;
    using Douts = hn::ScalableTag<std::make_signed_t<Output>>;
    using Vouts = hn::VFromD<Douts>;

    HWY_STATIC_CONSTEXPR Usize input_lanes{hn::Lanes(Din())};
    HWY_STATIC_CONSTEXPR Usize output_lanes{hn::Lanes(Dout())};
    HWY_STATIC_CONSTEXPR Usize padded_input_size{pad_up(Op::size, unroll * input_lanes * factor)};
    HWY_STATIC_CONSTEXPR Usize padded_output_size{pad_up(Op::size, unroll * output_lanes)};
    HWY_STATIC_CONSTEXPR Usize m_input_padding{padded_input_size - Op::size};
    HWY_STATIC_CONSTEXPR Usize m_output_padding{padded_output_size - Op::size};
    HWY_STATIC_CONSTEXPR Usize input_chunks{padded_input_size / (input_lanes * unroll * factor)};
    HWY_STATIC_CONSTEXPR Usize output_chunks{padded_output_size / (output_lanes * unroll)};

    // input [chunk][unroll][factor][lane], output [chunk][unroll][lane]
    using InputExt  = md::extents<Usize, HWY_CONSTEXPR_EXT(input_chunks), unroll, factor, HWY_CONSTEXPR_EXT(input_lanes)>;
    using OutputExt = md::extents<Usize, HWY_CONSTEXPR_EXT(output_chunks), unroll, HWY_CONSTEXPR_EXT(output_lanes)>;
    HWY_STATIC_CONSTEXPR InputExt  input_ext{input_chunks, unroll, factor, input_lanes};
    HWY_STATIC_CONSTEXPR OutputExt output_ext{output_chunks, unroll, output_lanes};

    explicit KernelDef(const Layer<Op>&) noexcept {}

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("simd,target={},unroll={}", hwy::TargetName(HWY_TARGET), unroll);
    }

    [[nodiscard]] Usize input_padding() const noexcept override { return m_input_padding; }
    [[nodiscard]] Usize output_padding() const noexcept override { return m_output_padding; }

    void forward(const Input* const HWY_RESTRICT in_ptr, Output* const HWY_RESTRICT out_ptr) const noexcept override {
        md::mdspan<const Input, InputExt> in{in_ptr, input_ext};
        md::mdspan<Output, OutputExt>     out{out_ptr, output_ext};

        DECLARE_REG_BANK(unroll * factor, Vin)
        for (Usize c = 0; c < in.extent(0); ++c) {
            for (Usize u = 0; u < unroll; ++u) {
                for (Usize f = 0; f < factor; ++f) {
                    const Usize r = u * factor + f;
                    *regs[r]      = hn::Load(Din(), &MD_ACCESS(in, c, u, f, 0));
                    if constexpr (Op::shift != 0) {
                        *regs[r] = hn::ShiftRight<Op::shift>(*regs[r]);
                    }
                }
            }
            store_demoted<0>(regs, out, c);
        }
    }

  private:
    template <Usize N, typename V>
        requires(is_power_of_two(N))
    HWY_INLINE static auto demote_tree(std::span<V*, N> in_regs) noexcept {
        if constexpr (N == 1) {
            return *in_regs[0];
        } else {
            using D             = hn::DFromV<V>;
            using Dhalf         = hn::RepartitionToNarrow<D>;
            using Vhalf         = hn::VFromD<Dhalf>;
            constexpr Usize half = N / 2;
            DECLARE_REG_BANK(half, Vhalf)
            for (Usize i{0}; i < half; ++i) {
                *regs[i] = hn::OrderedDemote2To(Dhalf(), *in_regs[2 * i], *in_regs[2 * i + 1]);
            }
            return demote_tree<half>(regs);
        }
    }

    template <Usize Offset>
    HWY_INLINE static void store_demoted(std::span<Vin*, unroll * factor>     regs,
                                         const md::mdspan<Output, OutputExt>& out,
                                         const Usize                          c) noexcept {
        if constexpr (Offset < unroll) {
            if constexpr (factor == 1) {
                // Same width: only clamp (Input is signed, Output unsigned of the same size).
                const Vin clamped = hn::Min(hn::Max(*regs[Offset], hn::Zero(Din())), hn::Set(Din(), Op::max));
                hn::Store(hn::BitCast(Dout(), clamped), Dout(), &MD_ACCESS(out, c, Offset, 0));
            } else {
                const Vouts demoted = demote_tree<factor>(regs.template subspan<Offset * factor, factor>());
                const Vout  clamped = hn::BitCast(Dout(), hn::Max(hn::Zero(Douts()), demoted));
                hn::Store(clamped, Dout(), &MD_ACCESS(out, c, Offset, 0));
            }
            store_demoted<Offset + 1>(regs, out, c);
        }
    }
};

#endif // HWY_TARGET != HWY_SCALAR

} // namespace chepp::nnue::layers::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#endif
