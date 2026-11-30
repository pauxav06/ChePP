#include "sqr_relu.tpp"

#include "macros.h"

#if defined(CHEPP_SQR_RELU_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CHEPP_SQR_RELU_INL_H_
#undef CHEPP_SQR_RELU_INL_H_
#else
#define CHEPP_SQR_RELU_INL_H_
#endif

#include <hwy/highway.h>
#include "layer-inl.h"

HWY_BEFORE_NAMESPACE();
namespace chepp::nnue::layers::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

template <IsSqrClippedRelu Op, ScalarConfig cfg>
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
            const I64 x = in[i];
            out[i]      = static_cast<Output>(std::min<I64>((x * x) >> Op::shift, Op::max));
        }
    }
};

#if HWY_TARGET != HWY_SCALAR

// Four i32 vectors per output vector: saturate to i16, square through the high half of the 16-bit
// product, shift the rest of the way, then saturate to i8. Saturating to i16 first is exact because
// any |x| >= 32767 squares far past the clip.
template <IsSqrClippedRelu Op, SqrClippedReluSimdConfig cfg>
    requires(cfg.unroll >= 1 && cfg.unroll <= 4)
struct KernelDef<Op, cfg> final : Kernel<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;

    static constexpr Usize unroll{cfg.unroll};

    using Din  = hn::ScalableTag<Input>;
    using D16  = hn::RepartitionToNarrow<Din>;
    using D8   = hn::RepartitionToNarrow<D16>;
    using Dout = hn::ScalableTag<Output>;

    HWY_STATIC_CONSTEXPR Usize input_lanes{hn::Lanes(Din())};
    HWY_STATIC_CONSTEXPR Usize output_lanes{hn::Lanes(Dout())};
    HWY_STATIC_CONSTEXPR Usize step{unroll * output_lanes};
    HWY_STATIC_CONSTEXPR Usize padded_size{pad_up(Op::size, step)};
    HWY_STATIC_CONSTEXPR Usize m_padding{padded_size - Op::size};

    explicit KernelDef(const Layer<Op>&) noexcept {}

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("simd,target={},unroll={}", hwy::TargetName(HWY_TARGET), unroll);
    }

    [[nodiscard]] Usize input_padding() const noexcept override { return m_padding; }
    [[nodiscard]] Usize output_padding() const noexcept override { return m_padding; }

    void forward(const Input* const HWY_RESTRICT in, Output* const HWY_RESTRICT out) const noexcept override {
        const Din d;
        for (Usize j = 0; j < padded_size; j += step) {
            for (Usize u = 0; u < unroll; ++u) {
                const Input* const HWY_RESTRICT src = in + j + u * output_lanes;
                const auto w0 = hn::OrderedDemote2To(D16(), hn::Load(d, src), hn::Load(d, src + input_lanes));
                const auto w1 =
                    hn::OrderedDemote2To(D16(), hn::Load(d, src + 2 * input_lanes), hn::Load(d, src + 3 * input_lanes));
                const auto s0 = hn::ShiftRight<Op::shift - 16>(hn::MulHigh(w0, w0));
                const auto s1 = hn::ShiftRight<Op::shift - 16>(hn::MulHigh(w1, w1));
                hn::Store(hn::BitCast(Dout(), hn::OrderedDemote2To(D8(), s0, s1)), Dout(), out + j + u * output_lanes);
            }
        }
    }
};

#endif // HWY_TARGET != HWY_SCALAR

} // namespace chepp::nnue::layers::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#endif
