#include "nnue.h"

#include "generated/weights.h"

#include <algorithm>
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

    auto load = [&]<typename Op>(LayerPtr<Op>& dst) {
        if (error.has_value()) {
            return;
        }
        if (auto layer = load_layer<Op>(registry, bytes); layer.has_value()) {
            dst = std::move(*layer);
        } else {
            error = std::move(layer.error());
        }
    };

    load(res.accum);
    load(res.psqt);
    load(res.relu0);
    for (auto& l : res.aff0) {
        load(l);
    }
    load(res.relu1);
    for (auto& l : res.aff1) {
        load(l);
    }
    load(res.relu2);
    for (auto& l : res.aff2) {
        load(l);
    }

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
    auto make = [&](const auto& layer) {
        auto kernel = registry.make_default_kernel(*layer);
        ASSERT(kernel != nullptr);
        return kernel;
    };

    Kernels k{};
    k.accum = make(layers.accum);
    k.psqt  = make(layers.psqt);
    k.relu0 = make(layers.relu0);
    k.relu1 = make(layers.relu1);
    k.relu2 = make(layers.relu2);
    for (Usize b = 0; b < buckets; ++b) {
        k.aff0[b] = make(layers.aff0[b]);
        k.aff1[b] = make(layers.aff1[b]);
        k.aff2[b] = make(layers.aff2[b]);
    }
    return k;
}

std::optional<Kernels>
make_best_kernels(const KernelRegistry& registry, const Layers& layers, const std::stop_token& stop_token) noexcept {
    bool ok   = true;
    auto make = [&](const auto& layer) {
        auto kernel = ok ? registry.make_best_kernel(*layer, stop_token) : nullptr;
        ok          = ok && kernel != nullptr;
        return kernel;
    };

    Kernels k{};
    k.accum = make(layers.accum);
    k.psqt  = make(layers.psqt);
    k.relu0 = make(layers.relu0);
    k.relu1 = make(layers.relu1);
    k.relu2 = make(layers.relu2);
    for (Usize b = 0; b < buckets; ++b) {
        k.aff0[b] = make(layers.aff0[b]);
        k.aff1[b] = make(layers.aff1[b]);
        k.aff2[b] = make(layers.aff2[b]);
    }
    if (!ok) {
        return std::nullopt;
    }
    return k;
}

std::string describe(const Layers& layers, const Kernels& kernels) noexcept {
    std::string res{};
    auto        out  = std::back_inserter(res);
    auto        line = [&](const std::string_view prefix, const auto& layer, const auto& kernel) {
        fmt::format_to(out, "{:<10}{} ({})\n", prefix, layer->name(), kernel->name());
    };

    line("accum", layers.accum, kernels.accum);
    line("psqt", layers.psqt, kernels.psqt);
    line("relu0", layers.relu0, kernels.relu0);
    for (Usize b = 0; b < buckets; ++b) {
        line(fmt::format("aff0[{}]", b), layers.aff0[b], kernels.aff0[b]);
    }
    line("relu1", layers.relu1, kernels.relu1);
    for (Usize b = 0; b < buckets; ++b) {
        line(fmt::format("aff1[{}]", b), layers.aff1[b], kernels.aff1[b]);
    }
    line("relu2", layers.relu2, kernels.relu2);
    for (Usize b = 0; b < buckets; ++b) {
        line(fmt::format("aff2[{}]", b), layers.aff2[b], kernels.aff2[b]);
    }
    return res;
}

Network::Sizes Network::compute_sizes(const Kernels& k) noexcept {
    const Usize accum = Accum::output_size + std::max(k.accum->padding(), k.relu0->input_padding());
    const Usize psqt  = Psqt::output_size + k.psqt->padding();

    // relu0 writes both perspectives back to back: [side][~side]
    const Usize relu0 =
        2 * Relu0::size + std::max(k.relu0->output_padding(), max_over_buckets(k.aff0, input_padding));
    const Usize aff0 =
        Aff0::output_size + std::max(max_over_buckets(k.aff0, output_padding), k.relu1->input_padding());
    const Usize relu1 = Relu1::size + std::max(k.relu1->output_padding(), max_over_buckets(k.aff1, input_padding));
    const Usize aff1 =
        Aff1::output_size + std::max(max_over_buckets(k.aff1, output_padding), k.relu2->input_padding());
    const Usize relu2 = Relu2::size + std::max(k.relu2->output_padding(), max_over_buckets(k.aff2, input_padding));
    const Usize aff2  = Aff2::output_size + max_over_buckets(k.aff2, output_padding);

    return Sizes{
        .accum = aligned_stride<I16>(accum),
        .psqt  = aligned_stride<I32>(psqt),
        .relu  = std::max({relu0, relu1, relu2}),
        .aff   = std::max({aff0, aff1, aff2}),
    };
}

Network::Network(Kernels kernels) noexcept
    : m_kernels(std::move(kernels)), m_sizes(compute_sizes(m_kernels)),
      m_accum_stack(stack_size * 2 * m_sizes.accum), m_psqt_stack(stack_size * 2 * m_sizes.psqt),
      m_relu(m_sizes.relu), m_aff(m_sizes.aff), m_cache_accum(N_COLORS * N_SQUARES * m_sizes.accum),
      m_cache_psqt(N_COLORS * N_SQUARES * m_sizes.psqt) {
    static_assert(Relu0::size % 256 == 0);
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
    const auto [pos, mat] = forward_bucket(side, bucket());
    return pos + mat;
}

void Network::dbg_uci(const Color side) noexcept {
    fmt::print(stdout, "{:<8}{:<8}{:<8}{}\n", "Bucket", "PSQT", "Pos", "Total");
    for (Usize b = 0; b < buckets; ++b) {
        const auto [pos, mat] = forward_bucket(side, b);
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

std::pair<I32, I32> Network::forward_bucket(const Color side, const Usize b) noexcept {
    const auto& k = m_kernels;

    k.relu0->forward(accum(m_top, side), m_relu.data());
    k.relu0->forward(accum(m_top, ~side), m_relu.data() + Relu0::size);

    k.aff0[b]->forward(m_relu.data(), m_aff.data());
    k.relu1->forward(m_aff.data(), m_relu.data());
    k.aff1[b]->forward(m_relu.data(), m_aff.data());
    k.relu2->forward(m_aff.data(), m_relu.data());
    k.aff2[b]->forward(m_relu.data(), m_aff.data());

    const I32 pos = m_aff[0] * 600 / (64 * 127);
    const I32 mat = (psqt(m_top, side)[b] - psqt(m_top, ~side)[b]) / 2;
    return {pos, mat};
}

void Network::refresh(const Position& pos, const Color side) noexcept {
    const Square ksq            = pos.ksq(side);
    const auto   boards         = FT::piece_boards(pos);
    auto&        cached         = m_cache_boards[idx(side)][idx(ksq)];
    const auto [added, removed] = FT::get_cache_diff(cached, boards, ksq, side);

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
