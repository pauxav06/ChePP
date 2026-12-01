#include "nnue.h"

#include "generated/weights.h"

#include <algorithm>
#include <cstring>
#include <optional>

namespace chepp::nnue {

namespace {

template <typename Op>
Result<LayerPtr<Op>> load_layer(const KernelRegistry& registry, std::span<const U8>& bytes) {
    auto layer = registry.make_layer<Op>();
    if (layer == nullptr) {
        return fail(Errc::LayerNotRegistered);
    }
    const auto read = layer->load(bytes);
    if (!read.has_value()) {
        return tl::unexpected{read.error()};
    }
    bytes = bytes.subspan(*read);
    return layer;
}

template <typename K, typename F>
Usize max_over_buckets(const std::array<K, buckets>& kernels, F&& f) {
    Usize res = 0;
    for (const auto& k : kernels) {
        res = std::max(res, f(*k));
    }
    return res;
}

constexpr auto input_padding  = [](const auto& k) { return k.input_padding(); };
constexpr auto output_padding = [](const auto& k) { return k.output_padding(); };

template <typename T>
Usize aligned_stride(const Usize n) {
    return pad_up(n, std::max(simd_alignment() / sizeof(T), Usize{1}));
}

} // namespace

Result<Layers> load_layers(const KernelRegistry& registry, std::span<const U8> bytes) noexcept {
    Layers               res{};
    std::optional<Error> error{};

    for_each_layer(
        [&]<typename Op>(LayerId, LayerPtr<Op>& dst) {
            if (error.has_value()) {
                return;
            }
            if (auto layer = load_layer<Op>(registry, bytes); layer.has_value()) {
                dst = std::move(*layer);
            } else {
                error = std::move(layer.error());
            }
        },
        res);

    if (error.has_value()) {
        return tl::unexpected{std::move(*error)};
    }
    if (!bytes.empty()) {
        return fail(Errc::TrailingNetworkData, fmt::format("{} bytes", bytes.size()));
    }
    return res;
}

Result<Layers> load_embedded_layers(const KernelRegistry& registry) noexcept {
    return load_layers(registry, std::span<const U8>{GENERATED_WEIGHTS.data(), GENERATED_WEIGHTS.size()});
}

Kernels make_default_kernels(const KernelRegistry& registry, const Layers& layers) noexcept {
    Kernels k{};
    for_each_layer(
        [&](LayerId, const auto& layer, auto& kernel) {
            kernel = registry.make_default_kernel(*layer);
            ASSERT(kernel != nullptr);
        },
        layers,
        k);
    return k;
}

std::optional<Kernels> make_best_kernels(const KernelRegistry&  registry,
                                         const Layers&          layers,
                                         const LayerSamples&    samples,
                                         const std::stop_token& stop_token) noexcept {
    bool    ok = true;
    Kernels k{};
    for_each_layer(
        [&](LayerId, const auto& layer, auto& kernel, const auto& set) {
            if (ok) {
                kernel = registry.make_best_kernel(*layer, stop_token, set.records());
                ok     = kernel != nullptr;
            }
        },
        layers,
        k,
        samples.inputs);
    if (!ok) {
        return std::nullopt;
    }

    const bool has_tops = std::ranges::any_of(samples.top, [](const auto& set) { return !set.records().empty(); });
    if (!has_tops) {
        return k;
    }
    Kernels defaults = make_default_kernels(registry, layers);
    auto    forward  = [&samples](const Kernels& kernels) -> BenchmarkClosure {
        return [net = std::make_shared<Network>(kernels), &samples](BenchmarkClosureInput) -> BenchmarkClosureOutput {
            BenchmarkClosureOutput sum = 0;
            for (Usize b = 0; b < buckets; ++b) {
                for (const auto& top : samples.top[b].records()) {
                    sum += static_cast<BenchmarkClosureOutput>(net->replay(top.data(), b));
                }
            }
            return sum;
        };
    };
    const std::array closures{forward(defaults), forward(k)};
    const auto       costs = time_closures(closures, stop_token);
    if (costs.empty()) {
        return std::nullopt;
    }
    if (costs[1] >= costs[0]) {
        defaults.accum = k.accum;
        defaults.psqt  = k.psqt;
        return defaults;
    }
    return k;
}

std::string describe(const Layers& layers, const Kernels& kernels) noexcept {
    std::string res{};
    auto        out = std::back_inserter(res);
    for_each_layer(
        [&](const LayerId id, const auto& layer, const auto& kernel) {
            const auto prefix = id.bucket < 0 ? std::string{id.name} : fmt::format("{}[{}]", id.name, id.bucket);
            fmt::format_to(out, "{:<10}{} ({})\n", prefix, layer->name(), kernel->name());
        },
        layers,
        kernels);
    return res;
}

// m_relu: pairwise [side][~side], then [squared 16][clipped 16] (clipped via aligned scratch), then relu2.
Network::Sizes Network::compute_sizes(const Kernels& k) noexcept {
    const Usize accum = Accum::output_size + k.accum->padding();
    const Usize psqt  = Psqt::output_size + k.psqt->padding();

    const Usize pairwise =
        2 * Pairwise::output_size + std::max(k.pairwise->output_padding(), max_over_buckets(k.aff0, input_padding));
    const Usize aff0 = Aff0::output_size +
                       std::max({max_over_buckets(k.aff0, output_padding), k.sqr0->input_padding(), k.relu1->input_padding()});
    const Usize scratch = aligned_stride<U8>(
        std::max(SqrRelu0::size + k.sqr0->output_padding(), Aff1::input_size + max_over_buckets(k.aff1, input_padding)));
    const Usize act1 = scratch + Relu1::size + k.relu1->output_padding();
    const Usize aff1 =
        Aff1::output_size + std::max(max_over_buckets(k.aff1, output_padding), k.relu2->input_padding());
    const Usize relu2 = Relu2::size + std::max(k.relu2->output_padding(), max_over_buckets(k.aff2, input_padding));
    const Usize aff2  = Aff2::output_size + max_over_buckets(k.aff2, output_padding);

    return Sizes{
        .accum = aligned_stride<I16>(accum),
        .psqt  = aligned_stride<I32>(psqt),
        .relu    = std::max({pairwise, act1, relu2}),
        .aff     = std::max({aff0, aff1, aff2}),
        .scratch = scratch,
    };
}

Network::Network(Kernels kernels) noexcept
    : m_kernels(std::move(kernels)), m_sizes(compute_sizes(m_kernels)),
      m_accum_stack(stack_size * 2 * m_sizes.accum), m_psqt_stack(stack_size * 2 * m_sizes.psqt),
      m_relu(m_sizes.relu), m_aff(m_sizes.aff), m_cache_accum(N_COLORS * N_SQUARES * m_sizes.accum),
      m_cache_psqt(N_COLORS * N_SQUARES * m_sizes.psqt) {
    static_assert(Accum::output_size % 256 == 0);
    m_buckets.reserve(stack_size);
    // every entry starts as the empty board: the biases
    const FT::FeatureT none = 0;
    for (const Color side : COLORS) {
        for (const Square ksq : SQUARES) {
            m_kernels.accum->forward(&none, 0, cached_accum(side, ksq));
            m_kernels.psqt->forward(&none, 0, cached_psqt(side, ksq));
        }
    }
}

I16* Network::cached_accum(const Color side, const Square ksq) noexcept {
    return m_cache_accum.data() + (idx(side) * N_SQUARES + idx(ksq)) * m_sizes.accum;
}

I32* Network::cached_psqt(const Color side, const Square ksq) noexcept {
    return m_cache_psqt.data() + (idx(side) * N_SQUARES + idx(ksq)) * m_sizes.psqt;
}

I16* Network::accum(const Usize ply, const Color side) noexcept {
    return m_accum_stack.data() + (ply * 2 + idx(side)) * m_sizes.accum;
}

I32* Network::psqt(const Usize ply, const Color side) noexcept {
    return m_psqt_stack.data() + (ply * 2 + idx(side)) * m_sizes.psqt;
}

I32 Network::forward(const Color side) noexcept {
    const auto [pos, mat] = m_samples != nullptr ? forward_bucket<true>(side, bucket()) : forward_bucket<false>(side, bucket());
    return pos + mat;
}

I32 Network::replay(const I16* const top, const Usize b) noexcept {
    std::copy_n(top, Accum::output_size, accum(m_top, Color::WHITE));
    std::copy_n(top + Accum::output_size, Accum::output_size, accum(m_top, Color::BLACK));
    return forward_bucket<false>(Color::WHITE, b).first;
}

void Network::record_update(const std::span<const FT::FeatureT> added,
                            const std::span<const FT::FeatureT> removed) noexcept {
    std::vector<FT::FeatureT> record{static_cast<FT::FeatureT>(added.size())};
    record.insert(record.end(), added.begin(), added.end());
    record.insert(record.end(), removed.begin(), removed.end());
    m_samples->inputs.accum.add(record);
    m_samples->inputs.psqt.add(record);
}

void Network::dbg_uci(const Color side) noexcept {
    fmt::print(stdout, "{:<8}{:<8}{:<8}{}\n", "Bucket", "PSQT", "Pos", "Total");
    for (Usize b = 0; b < buckets; ++b) {
        const auto [pos, mat] = forward_bucket<false>(side, b);
        fmt::print(stdout, "{:<8}{:<8}{:<8}{}{}\n", b, mat, pos, pos + mat, b == bucket() ? " <-" : "");
    }
}

void Network::init(const Position& pos) noexcept {
    m_buckets.clear();
    m_top = 1;
    m_buckets.push_back(static_cast<Usize>((pos.occupancy().popcount() - 1) / 4));
    for (const Color side : COLORS) {
        refresh(pos, side);
    }
}

void Network::update(const Position& prev, const Position& next) noexcept {
    DASSERT(m_top + 1 < stack_size);
    m_buckets.push_back(static_cast<Usize>((next.occupancy().popcount() - 1) / 4));
    ++m_top;
    for (const Color side : COLORS) {
        if (FT::needs_refresh(prev, next, side)) {
            refresh(next, side);
        } else {
            update(prev, next, side);
        }
    }
}

void Network::undo() noexcept {
    DASSERT(m_top > 1);
    m_buckets.pop_back();
    --m_top;
}

template <bool capture, typename Op>
void Network::step(const KernelPtr<Op>&      kernel,
                   SamplesOf<Op>* const      samples,
                   const typename Op::Input* in,
                   typename Op::Output*      out) noexcept {
    if constexpr (capture) {
        samples->add({in, input_count<Op>});
    }
    kernel->forward(in, out);
}

template <bool capture>
std::pair<I32, I32> Network::forward_bucket(const Color side, const Usize b) noexcept {
    const auto& k = m_kernels;

    if constexpr (capture) {
        std::vector<I16> top(accum(m_top, side), accum(m_top, side) + Accum::output_size);
        top.insert(top.end(), accum(m_top, ~side), accum(m_top, ~side) + Accum::output_size);
        m_samples->top[b].add(top);
    }
    auto* const in = capture ? &m_samples->inputs : nullptr;
    step<capture>(k.pairwise, capture ? &in->pairwise : nullptr, accum(m_top, side), m_relu.data());
    k.pairwise->forward(accum(m_top, ~side), m_relu.data() + Pairwise::output_size);

    step<capture>(k.aff0[b], capture ? &in->aff0[b] : nullptr, m_relu.data(), m_aff.data());
    const I32 skip = m_aff[Aff0::output_size - 1];
    step<capture>(k.sqr0, capture ? &in->sqr0 : nullptr, m_aff.data(), m_relu.data());
    step<capture>(k.relu1, capture ? &in->relu1 : nullptr, m_aff.data(), m_relu.data() + m_sizes.scratch);
    std::memcpy(m_relu.data() + SqrRelu0::size, m_relu.data() + m_sizes.scratch, Relu1::size);

    step<capture>(k.aff1[b], capture ? &in->aff1[b] : nullptr, m_relu.data(), m_aff.data());
    step<capture>(k.relu2, capture ? &in->relu2 : nullptr, m_aff.data(), m_relu.data());
    step<capture>(k.aff2[b], capture ? &in->aff2[b] : nullptr, m_relu.data(), m_aff.data());

    const I32 pos = (m_aff[0] + skip) * eval_scale / output_scale;
    const I32 mat = (psqt(m_top, side)[b] - psqt(m_top, ~side)[b]) / 2 * eval_scale / output_scale;
    return {pos, mat};
}

void Network::refresh(const Position& pos, const Color side) noexcept {
    const Square ksq            = pos.ksq(side);
    const auto   boards         = FT::piece_boards(pos);
    auto&        cached         = m_cache_boards[idx(side)][idx(ksq)];
    const auto [added, removed] = FT::get_cache_diff(cached, boards, ksq, side);

    if (m_samples != nullptr) {
        record_update(added, removed);
    }
    I16* const cache_accum = cached_accum(side, ksq);
    I32* const cache_psqt  = cached_psqt(side, ksq);
    m_kernels.accum->forward_incremental(
        cache_accum, added.data(), added.size(), removed.data(), removed.size(), accum(m_top, side));
    m_kernels.psqt->forward_incremental(
        cache_psqt, added.data(), added.size(), removed.data(), removed.size(), psqt(m_top, side));
    std::copy_n(accum(m_top, side), m_sizes.accum, cache_accum);
    std::copy_n(psqt(m_top, side), m_sizes.psqt, cache_psqt);
    cached = boards;
}

void Network::update(const Position& prev, const Position& next, const Color side) noexcept {
    const auto [added, removed] = FT::get_incremental_features(prev, next, side);
    if (m_samples != nullptr) {
        record_update(added, removed);
    }
    m_kernels.accum->forward_incremental(accum(m_top - 1, side),
                                         added.data(),
                                         added.size(),
                                         removed.data(),
                                         removed.size(),
                                         accum(m_top, side));
    m_kernels.psqt->forward_incremental(psqt(m_top - 1, side),
                                        added.data(),
                                        added.size(),
                                        removed.data(),
                                        removed.size(),
                                        psqt(m_top, side));
}

} // namespace chepp::nnue
