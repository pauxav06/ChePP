#include "pairwise.tpp"

#include "macros.h"

#if defined(CHEPP_PAIRWISE_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef CHEPP_PAIRWISE_INL_H_
#undef CHEPP_PAIRWISE_INL_H_
#else
#define CHEPP_PAIRWISE_INL_H_
#endif

#include <hwy/highway.h>
#include "layer-inl.h"

HWY_BEFORE_NAMESPACE();
namespace chepp::nnue::layers::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

template <IsPairwiseMul Op, ScalarConfig cfg>
struct KernelDef<Op, cfg> final : Kernel<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;

    explicit KernelDef(const Layer<Op>&) noexcept {}

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("scalar,target={}", hwy::TargetName(HWY_TARGET));
    }

    [[nodiscard]] Usize output_padding() const noexcept override { return 0; }

    void forward(const Input* const HWY_RESTRICT in, Output* const HWY_RESTRICT out) const noexcept override {
        for (Usize i = 0; i < Op::output_size; ++i) {
            const int a = std::clamp<int>(in[i], 0, Op::clip);
            const int b = std::clamp<int>(in[i + Op::output_size], 0, Op::clip);
            out[i]      = static_cast<Output>((a * b) >> Op::shift);
        }
    }
};

#if HWY_TARGET != HWY_SCALAR

// a is clipped to [0, clip] and shifted left by 16 - shift, b only clipped above; the high half of the
// 16-bit product is then (a * b) >> shift, negative when b < 0, and the saturating demotion to u8
// turns those into the 0 of the lower clip.
template <IsPairwiseMul Op, PairwiseSimdConfig cfg>
    requires(cfg.unroll >= 1 && cfg.unroll <= 8 && Op::output_size % (64 * cfg.unroll) == 0)
struct KernelDef<Op, cfg> final : Kernel<Op> {
    using Input  = Op::Input;
    using Output = Op::Output;

    static constexpr Usize unroll{cfg.unroll};

    using Din  = hn::ScalableTag<Input>;
    using Dout = hn::ScalableTag<Output>;
    using Vin  = hn::VFromD<Din>;

    HWY_STATIC_CONSTEXPR Usize input_lanes{hn::Lanes(Din())};
    HWY_STATIC_CONSTEXPR Usize output_lanes{hn::Lanes(Dout())};

    explicit KernelDef(const Layer<Op>&) noexcept {}

    [[nodiscard]] std::string name() const noexcept override {
        return fmt::format("simd,target={},unroll={}", hwy::TargetName(HWY_TARGET), unroll);
    }

    [[nodiscard]] Usize output_padding() const noexcept override { return 0; }

    void forward(const Input* const HWY_RESTRICT in, Output* const HWY_RESTRICT out) const noexcept override {
        const Din  d;
        const Vin  zero = hn::Zero(d);
        const Vin  clip = hn::Set(d, static_cast<Input>(Op::clip));
        const auto* HWY_RESTRICT second = in + Op::output_size;

        for (Usize j = 0; j < Op::output_size; j += unroll * output_lanes) {
            for (Usize u = 0; u < unroll; ++u) {
                const Usize i  = j + u * output_lanes;
                const Vin   a0 = hn::ShiftLeft<16 - Op::shift>(hn::Min(hn::Max(hn::Load(d, in + i), zero), clip));
                const Vin   a1 =
                    hn::ShiftLeft<16 - Op::shift>(hn::Min(hn::Max(hn::Load(d, in + i + input_lanes), zero), clip));
                const Vin b0 = hn::Min(hn::Load(d, second + i), clip);
                const Vin b1 = hn::Min(hn::Load(d, second + i + input_lanes), clip);
                hn::Store(hn::OrderedDemote2To(Dout(), hn::MulHigh(a0, b0), hn::MulHigh(a1, b1)), Dout(), out + i);
            }
        }
    }
};

#endif // HWY_TARGET != HWY_SCALAR

} // namespace chepp::nnue::layers::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#endif
