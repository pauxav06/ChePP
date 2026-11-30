#ifndef SEARCHER_H
#define SEARCHER_H

#include "core.h"
#include "history.h"
#include "move_ordering.h"
#include "network.h"
#include "search_stack.h"
#include "tm.h"
#include "tt.h"

#include <array>
#include <chrono>
#include <functional>
#include <memory>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace chepp {
    struct SearchThread {
        // values in hundredths are divided by 100 where they are used
        struct Parameters {
            int asp_depth{8};
            int asp_window{50};
            int asp_growth{2};

            int rfp_depth{9};
            int rfp_margin{77};
            int rfp_parent_eval_div{400};

            int nmp_depth{3};
            int nmp_improving_margin{76};
            int nmp_base_reduction{3};
            int nmp_depth_div{3};

            int probcut_depth{3};
            int probcut_margin{100};
            int probcut_reduction{4};

            int iir_depth{7};

            int lmp_depth{7};
            int lmp_improving_base{400}; // hundredths
            int lmp_improving_mult{89};  // hundredths
            int lmp_base{250};           // hundredths
            int lmp_mult{44};            // hundredths

            int history_prune_lmr_depth{3};
            int history_prune_margin{4000};

            int see_capture_depth{6};
            int see_capture_margin{15};
            int see_quiet_depth{8};
            int see_quiet_margin{50};

            int fp_depth{8};
            int fp_base{100};
            int fp_mult{90};

            int qs_delta_margin{150};

            int singular_depth{6};
            int singular_tt_depth_margin{3};
            int singular_double_margin{20};
            int singular_max_single{5};
            int singular_max_double{2};

            int lmr_quiet_base{20};    // hundredths
            int lmr_quiet_div{355};    // hundredths
            int lmr_noisy_base{135};   // hundredths
            int lmr_noisy_div{275};    // hundredths
            int lmr_history_div{4000};
            int lmr_deeper_base{70};
            int lmr_deeper_mult{12};
            int lmr_cutnode{1};

            int hist_bonus_mult{300};
            int hist_bonus_base{250};
            int hist_bonus_max{2500};
            int hist_malus_mult{350};
            int hist_malus_base{200};
            int hist_malus_max{2000};

            MoveSelector::Params scoring_parameters{};

            int multipv{1};

            bool operator==(const Parameters&) const = default;
        };

        // Calls f(name, value, min, max) for every tunable search parameter.
        template <typename F>
        static void
        for_each_tunable(Parameters& p, F&& f) {
            f("AspDepth", p.asp_depth, 1, 20);
            f("AspWindow", p.asp_window, 5, 200);
            f("AspGrowth", p.asp_growth, 2, 4);
            f("RfpDepth", p.rfp_depth, 1, 16);
            f("RfpMargin", p.rfp_margin, 20, 200);
            f("RfpParentEvalDiv", p.rfp_parent_eval_div, 50, 2000);
            f("NmpDepth", p.nmp_depth, 1, 8);
            f("NmpImprovingMargin", p.nmp_improving_margin, 0, 200);
            f("NmpBaseReduction", p.nmp_base_reduction, 1, 6);
            f("NmpDepthDiv", p.nmp_depth_div, 1, 8);
            f("ProbcutDepth", p.probcut_depth, 2, 10);
            f("ProbcutMargin", p.probcut_margin, 20, 400);
            f("ProbcutReduction", p.probcut_reduction, 2, 6);
            f("IirDepth", p.iir_depth, 2, 12);
            f("LmpDepth", p.lmp_depth, 1, 12);
            f("LmpImprovingBase", p.lmp_improving_base, 0, 1000);
            f("LmpImprovingMult", p.lmp_improving_mult, 10, 300);
            f("LmpBase", p.lmp_base, 0, 1000);
            f("LmpMult", p.lmp_mult, 10, 300);
            f("HistPruneLmrDepth", p.history_prune_lmr_depth, 1, 8);
            f("HistPruneMargin", p.history_prune_margin, 500, 16000);
            f("SeeCaptureDepth", p.see_capture_depth, 1, 12);
            f("SeeCaptureMargin", p.see_capture_margin, 1, 100);
            f("SeeQuietDepth", p.see_quiet_depth, 1, 16);
            f("SeeQuietMargin", p.see_quiet_margin, 5, 200);
            f("FpDepth", p.fp_depth, 1, 16);
            f("FpBase", p.fp_base, 0, 400);
            f("FpMult", p.fp_mult, 20, 300);
            f("QsDeltaMargin", p.qs_delta_margin, 0, 600);
            f("SingularDepth", p.singular_depth, 4, 12);
            f("SingularTtDepthMargin", p.singular_tt_depth_margin, 1, 6);
            f("SingularDoubleMargin", p.singular_double_margin, 0, 100);
            f("LmrQuietBase", p.lmr_quiet_base, -100, 200);
            f("LmrQuietDiv", p.lmr_quiet_div, 150, 600);
            f("LmrNoisyBase", p.lmr_noisy_base, -100, 300);
            f("LmrNoisyDiv", p.lmr_noisy_div, 150, 600);
            f("LmrHistoryDiv", p.lmr_history_div, 1000, 16000);
            f("LmrDeeperBase", p.lmr_deeper_base, 0, 200);
            f("LmrDeeperMult", p.lmr_deeper_mult, 0, 50);
            f("LmrCutnode", p.lmr_cutnode, 0, 3);
            f("HistBonusMult", p.hist_bonus_mult, 50, 1000);
            f("HistBonusBase", p.hist_bonus_base, 0, 1000);
            f("HistBonusMax", p.hist_bonus_max, 500, 8000);
            f("HistMalusMult", p.hist_malus_mult, 50, 1000);
            f("HistMalusBase", p.hist_malus_base, 0, 1000);
            f("HistMalusMax", p.hist_malus_max, 500, 8000);
        }

        struct Cache {
            std::array<std::array<int, MAX_MOVES>, 2>                      lmp{};
            std::array<std::array<std::array<int, MAX_MOVES>, MAX_PLY>, 2> lmr{};
        };

        struct Statistics {
            uint64_t                                       nodes{0};
            uint64_t                                       tt_hits{0};
            uint64_t                                       tb_hits{0};
            std::chrono::high_resolution_clock::time_point t_start{};
        };

        explicit SearchThread(const Parameters&                           parameters,
                              const int                                   id,
                              TimeManager*                                tm,
                              TT*                                         tt,
                              Histories&                                  histories,
                              const Cache&                                cache,
                              const Positions&                            pos,
                              const std::shared_ptr<nnue::Network>& network)
            : m_thread_id(id), m_parameters(parameters), m_base_pos(pos), m_tm(tm), m_tt(tt), m_correction(&histories.correction),
              m_cache(cache), m_search_stack(pos, network, histories) {
        }
        // control
        int        m_thread_id;
        Parameters m_parameters;
        Positions m_base_pos;
        // shared states
        TimeManager* m_tm;
        TT*          m_tt;
        CorrectionHistory* m_correction;
        const Cache& m_cache;
        // thread local states
        Statistics  m_statistics;
        SearchStack m_search_stack;
        Move        root_best_move;
        std::vector<Move> root_pv{};
        std::vector<Move> m_root_excluded{}; // root moves skipped: the lines already found this iteration
        int         completed_depth{0};
        int         root_score{-INF};
        std::array<uint64_t, 4096> m_root_move_nodes{};

        [[nodiscard]] static std::unique_ptr<Cache>
        make_cache(const Parameters& p) {
            auto cache = std::make_unique<Cache>();
            for (int d = 1; d < MAX_MOVES; ++d) {
                const int dd      = std::min(d, 8) * std::min(d, 8);
                cache->lmp[0][d] = (p.lmp_base + p.lmp_mult * dd) / 100;
                cache->lmp[1][d] = (p.lmp_improving_base + p.lmp_improving_mult * dd) / 100;
            }

            for (int d = 1; d < MAX_PLY; ++d) {
                for (int m = 1; m < MAX_MOVES; ++m) {
                    const double lm     = std::log(m) * std::log(d);
                    cache->lmr[0][d][m] = static_cast<int>(p.lmr_noisy_base / 100.0 + lm / (p.lmr_noisy_div / 100.0));
                    cache->lmr[1][d][m] = static_cast<int>(p.lmr_quiet_base / 100.0 + lm / (p.lmr_quiet_div / 100.0));
                }
            }
            return cache;
        }

        [[nodiscard]] int
        ply() const {
            return m_search_stack.ply();
        }
        [[nodiscard]] SearchStack::Node&
        ss() {
            return m_search_stack[m_search_stack.ply()];
        }
        [[nodiscard]] const SearchStack::Node&
        ss() const {
            return m_search_stack[m_search_stack.ply()];
        }
        void
        do_move(const Move move, const bool update_nnue = true) {
            m_search_stack.do_move(move, update_nnue);
        }
        void
        undo_move(const bool update_nnue = true) {
            m_search_stack.undo_move(update_nnue);
        }

        int32_t
        evaluate() {
            // assert(!ss().position->in_check(ss().position->side_to_move()));
            // assert(!is_draw());

            auto eval = ss().network->forward(ss().position->side_to_move());
            // below the tablebase and mate score bands
            eval = std::clamp(eval, LOSS_TB + MAX_PLY + 1, WIN_TB - MAX_PLY - 1);
            eval -= eval * ss().position->halfmove_clock() / 101;
            return eval;
        }

        // Tablebase score of the current node, or INVALID when it is not covered.
        [[nodiscard]] int
        probe_tablebase() {
            const auto wdl = probe_wdl(ss().position());
            if (!wdl.has_value()) {
                return INVALID;
            }
            m_statistics.tb_hits++;
            switch (*wdl) {
                case TbWdl::Win: return WIN_TB - ply();
                case TbWdl::Loss: return LOSS_TB + ply();
                default: return 0;
            }
        }

        // Whether the static eval rose since the last time this side was to move outside of check.
        [[nodiscard]] bool
        is_improving() const {
            if (ss().in_check) return false;
            const SearchStack::Node* before = ss().prev != nullptr ? ss().prev->prev : nullptr;
            if (before != nullptr && before->in_check) before = before->prev != nullptr ? before->prev->prev : nullptr;
            if (before == nullptr) return true;
            return !before->in_check && ss().static_eval > before->static_eval;
        }

        [[nodiscard]] bool
        is_draw() const {
            return ss().is_repetition || ss().position->halfmove_clock() >= 100 ||
                   is_insufficient_material(ss().position());
        }

        static std::string
        format_pv_line(const std::vector<Move>& pv_line) {
            std::string out;
            for (const auto m : pv_line) {
                if (!out.empty()) out += ' ';
                out += uci::to_string(m);
            }
            return out;
        }

        static std::string
        format_score(const int score) {
            if (score >= MATE_IN_MAX_PLY) return fmt::format("mate {}", (MATE - score + 1) / 2);
            if (score <= MATED_IN_MAX_PLY) return fmt::format("mate {}", -(score - MATED) / 2);
            return fmt::format("cp {}", score);
        }

        void
        IterativeDeepening();

        [[nodiscard]] double
        time_scale(int depth, int stability, int score_drop) const;
        void
        set_root_best();

        void
        update_pv(Move move);

        int
        AspirationWindow(int depth, int prev_eval, bool primary);
        int
        Negamax(int depth, int alpha, int beta, bool cutnode);
        int
        QSearch(int alpha, int beta);
    };

    inline void
    SearchThread::IterativeDeepening() {
        m_statistics.t_start = std::chrono::high_resolution_clock::now();
        Move prev_best       = Move::none();
        int  stability       = 0;

        const int n_legal = static_cast<int>(legal_moves(m_base_pos.last()).size());
        const int n_lines = m_thread_id == 0 ? std::clamp(m_parameters.multipv, 1, std::max(n_legal, 1)) : 1;

        struct Line {
            Move              move;
            int               score;
            std::vector<Move> pv;
        };
        std::vector<int>  prev_evals(static_cast<size_t>(n_lines), evaluate());
        std::vector<Line> lines;

        const int max_depth = std::min(m_tm->depth_limit(), MAX_PLY - 1);
        for (int depth = 1; depth <= max_depth && !m_tm->should_stop(); ++depth) {
            m_root_excluded.clear();
            lines.clear();
            for (int k = 0; k < n_lines; ++k) {
                if (k > 0) m_search_stack[0].best_move = Move::none();
                const int eval = AspirationWindow(depth, prev_evals[static_cast<size_t>(k)], k == 0);
                assert(eval > -INF && eval < INF);
                if (m_tm->should_stop()) break;

                const SearchStack::Node& root = m_search_stack[0];
                if (root.best_move == Move::none()) break;
                std::vector<Move> pv{root.best_move};
                if (root.pv_len > 0 && root.pv[0] == root.best_move) pv.assign(root.pv.begin(), root.pv.begin() + root.pv_len);
                lines.push_back({root.best_move, eval, std::move(pv)});
                m_root_excluded.push_back(root.best_move);
            }
            m_root_excluded.clear();

            if (m_tm->should_stop() || lines.empty()) { // the iteration was cut short, its result is discarded
                break;
            }
            // the first line is the move played; the others are shown best first
            std::stable_sort(lines.begin() + 1, lines.end(), [](const Line& x, const Line& y) { return x.score > y.score; });
            const int eval       = lines.front().score;
            const int score_drop = prev_evals.front() - eval;
            for (size_t k = 0; k < lines.size(); ++k) prev_evals[k] = lines[k].score;
            completed_depth = depth;
            root_score      = eval;

            stability     = root_best_move == prev_best ? std::min(stability + 1, 4) : 0;
            prev_best     = root_best_move;

            if (m_thread_id == 0) {
                const auto elapsed = std::max<int64_t>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::high_resolution_clock::now() - m_statistics.t_start)
                        .count(),
                    1);
                for (size_t k = 0; k < lines.size(); ++k) {
                    fmt::println(stdout,
                                 "info depth {} multipv {} score {} nodes {} nps {} hashfull {} tbhits {} time {} pv {}",
                                 depth,
                                 k + 1,
                                 format_score(lines[k].score),
                                 m_statistics.nodes,
                                 m_statistics.nodes * 1000 / static_cast<uint64_t>(elapsed),
                                 m_tt->hashfull(),
                                 m_statistics.tb_hits,
                                 elapsed,
                                 format_pv_line(lines[k].pv));
                }
                std::fflush(stdout);

                if (m_tm->soft_limit_reached(time_scale(depth, stability, score_drop))) {
                    m_tm->stop();
                }
            }
        }
        if (m_thread_id == 0) {
            m_tm->stop();
        }
    }

    inline double
    SearchThread::time_scale(const int depth, const int stability, const int score_drop) const {
        if (depth < 6 || root_best_move == Move::none()) {
            return 1.0;
        }
        static constexpr std::array<double, 5> stability_scale{2.0, 1.3, 1.05, 0.9, 0.8};

        const double best_nodes = static_cast<double>(m_root_move_nodes[root_best_move.raw() & 0xFFF]);
        const double fraction   = best_nodes / static_cast<double>(std::max<uint64_t>(m_statistics.nodes, 1));
        const double node_scale = (1.5 - fraction) * 1.35;
        const double drop_scale = std::clamp(1.0 + score_drop / 100.0, 0.9, 1.6);

        return stability_scale[stability] * node_scale * drop_scale;
    }

    inline void
    SearchThread::set_root_best() {
        const SearchStack::Node& root = m_search_stack[0];
        root_best_move                = root.best_move;
        if (root.pv_len > 0 && root.pv[0] == root.best_move) {
            root_pv.assign(root.pv.begin(), root.pv.begin() + root.pv_len);
        } else {
            root_pv.assign(1, root.best_move);
        }
    }

    inline void
    SearchThread::update_pv(const Move move) {
        SearchStack::Node&       node  = ss();
        const SearchStack::Node& child = m_search_stack.child();
        node.pv[0]        = move;
        const int n       = std::min(child.pv_len, MAX_PLY - 1);
        std::copy_n(child.pv.begin(), n, node.pv.begin() + 1);
        node.pv_len = n + 1;
    }

    // primary: the first line, whose best move is the thread's result
    inline int
    SearchThread::AspirationWindow(const int depth, const int prev_eval, const bool primary) {
        if (depth < m_parameters.asp_depth) {
            const int eval = Negamax(depth, -INF_SCORE, INF_SCORE, false);
            if (primary && (!m_tm->should_stop() || root_best_move == Move::none())) {
                set_root_best();
            }
            return eval;
        }

        int window = m_parameters.asp_window;
        int alpha  = prev_eval - window;
        int beta   = prev_eval + window;

        int eval = Negamax(depth, alpha, beta, false);

        if (m_tm->should_stop()) {
            return eval;
        }

        while (eval <= alpha || eval >= beta) {
            if (eval <= alpha) {
                window = window * m_parameters.asp_growth;
                alpha  = std::clamp(eval - window, -INF_SCORE, INF_SCORE);
            } else if (eval >= beta) {
                window = window * m_parameters.asp_growth;
                beta   = std::clamp(eval + window, -INF_SCORE, INF_SCORE);
                if (primary) set_root_best();
            }

            eval = Negamax(depth, alpha, beta, false);
            if (m_tm->should_stop()) {
                return eval;
            }
        }

        if (primary) set_root_best();
        return eval;
    }

    inline int
    SearchThread::Negamax(int depth, int alpha, int beta, bool cutnode) {
        // assert(depth >= 0);

        // quiescence search supposed to prevent horizon effect
        if (depth <= 0) return QSearch(alpha, beta);

        ss().pv_len = 0;

        if (m_thread_id == 0 && (m_statistics.nodes & 1023) == 0) {
            m_tm->update_time();
        }

        const int         alpha_org = alpha;
        const bool        is_pv     = beta - alpha > 1;
        const bool        is_root   = ply() == 0;
        const bool        in_check  = ss().position->in_check(ss().position->side_to_move());
        Positions::Handle pos       = ss().position;
        bool              improving = false;
        int               eval      = 0;

        // increase depth if we are in check
        if (in_check) {
            depth++;
        }

        m_statistics.nodes++;

        if (!is_root) {
            if (ply() >= MAX_PLY - 1) {
                return evaluate();
            }
            if (is_draw()) {
                return 0;
            }
            // this speeds up mate cases
            // our worse move is to be mated on the spot
            alpha = std::max(alpha, mated_in(ply()));
            // their best move is to mate next turn
            beta = std::min(beta, mate_in(ply() + 1));
            if (alpha >= beta) {
                return alpha;
            }
        }

        // Probe the TT to see if we have a candidate score
        auto       tt_hit   = m_tt->probe(ss().position->hash());
        const Move tt_move  = tt_hit.has_value() ? tt_hit->move : Move::none();
        const int  tt_score = tt_hit.has_value() ? TT::read_score(tt_hit->score, ply()) : 0;
        if (!is_pv && tt_hit.has_value() && ss().excluded == Move::none() && tt_hit->depth >= depth) {
            if (tt_hit->bound == TT::EXACT || (tt_hit->bound == TT::LOWER && tt_score >= beta) ||
                (tt_hit->bound == TT::UPPER && tt_score <= alpha)) {
                m_statistics.tt_hits++;
                return tt_score;
            }
        }
        if (ss().excluded != Move::none()) {
            tt_hit = std::nullopt; // the entry describes the search including the excluded move
            eval   = ss().static_eval;
        } else if (in_check) {
            ss().static_eval = eval = 0;
            ss().raw_eval           = 0;
        } else {
            ss().raw_eval    = tt_hit.has_value() ? tt_hit->static_eval : evaluate();
            ss().static_eval = eval = m_correction->correct(pos(), ss().raw_eval);
        }

        if (!is_root && ss().excluded == Move::none()) {
            if (const int tb = probe_tablebase(); tb != INVALID) {
                m_tt->store(ss().position->hash(),
                            static_cast<uint16_t>(std::min(depth + 6, MAX_PLY - 1)),
                            static_cast<int16_t>(TT::store_score(tb, ply())),
                            TT::EXACT,
                            Move::none(),
                            static_cast<int16_t>(ss().raw_eval));
                return tb;
            }
        }

        ss().in_check = in_check;
        improving     = is_improving();


        if (!is_pv && !in_check && !is_root && ss().excluded == Move::none()) {
            if (tt_hit.has_value() &&
                (tt_hit->bound == TT::EXACT || (tt_hit->bound == TT::LOWER && tt_score > eval) ||
                 (tt_hit->bound == TT::UPPER && tt_score < eval))) {
                eval = tt_score;
            }

            const Parameters& sp = m_parameters;
            if (ply() >= 2 && depth < sp.rfp_depth && eval >= beta &&
                pos->occupancy().popcount() > 4 // disable when nnue uses last bucket with high evals
                && eval - ((depth - as_int(improving)) * sp.rfp_margin) - ss().prev->static_eval / sp.rfp_parent_eval_div >= beta &&
                std::abs(eval) < MATE_IN_MAX_PLY && tt_move == Move::none()) {
                return eval;
            }

            if (cutnode && ss().static_eval > (beta - sp.nmp_improving_margin * as_int(improving)) &&
                pos->occupancy(pos->side_to_move(), KNIGHT, BISHOP, ROOK, QUEEN).any() && depth >= sp.nmp_depth &&
                (!tt_hit.has_value() || tt_hit->bound == TT::LOWER || eval >= beta)) {
                assert(pos->move().is_ok());

                int reduction = sp.nmp_base_reduction + depth / sp.nmp_depth_div;

                do_move(Move::null());
                int score = -Negamax(depth - reduction, -beta, -beta + 1, !cutnode);
                undo_move();

                if (m_tm->should_stop()) {
                    return 0;
                }

                if (score >= beta && score < MATE_IN_MAX_PLY) {
                    return score;
                }
            }

            int rbeta = std::min(beta + sp.probcut_margin, MATE - MAX_PLY - 1);
            if (depth >= sp.probcut_depth && abs(beta) < MATE_IN_MAX_PLY && (!tt_hit.has_value() || eval >= rbeta || tt_hit->depth < depth - 3)) {
                MoveSelector move_selector{
                    MoveSelector::Stage::ProbCut, ss(), m_parameters.scoring_parameters, true, tt_move};

                int score = 0;

                while (const auto pick = move_selector.next()) {
                    const auto [m, s] = *pick;
                    if (s < move_selector.params().good_capture) continue;

                    do_move(m);
                    score = -QSearch(-rbeta, -rbeta + 1);

                    if (score >= rbeta) {
                        score = -Negamax(depth - sp.probcut_reduction, -rbeta, -rbeta + 1, !cutnode);
                    }

                    undo_move();

                    if (score >= rbeta) {
                        m_tt->store(ss().position->hash(),
                                    static_cast<uint16_t>(depth - sp.probcut_reduction + 1),
                                    static_cast<int16_t>(TT::store_score(score, ply())),
                                    TT::LOWER,
                                    m,
                                    static_cast<int16_t>(ss().raw_eval));
                        return score;
                    }
                }
            }
        }

        const Parameters& sp = m_parameters;
        if (cutnode && depth >= sp.iir_depth && tt_move == Move::none()) {
            depth--;
        }

        int  best_score      = -INF;
        int  move_count      = 0;
        int  score           = -INF;
        Move local_best_move = Move::none();

        bool skip_quiets = false;

        MoveSelector selector{MoveSelector::Stage::Search, ss(), m_parameters.scoring_parameters, false, tt_move};

        struct ExploredMove {
            Move move;
            bool alpha_raise;
            bool beta_cutoff;
            int  score;
        };

        ArrayList<ExploredMove, MoveList::capacity()> explored_quiets;
        ArrayList<ExploredMove, MoveList::capacity()> explored_tacticals;

        while (const auto pick = selector.next()) {
            const auto [m, s] = *pick;
            if (m == ss().excluded) continue;
            if (is_root && ranges::find(m_root_excluded, m) != m_root_excluded.end()) continue;

            bool  is_quiet  = ss().position->is_quiet(m);
            auto& explored  = is_quiet ? explored_quiets : explored_tacticals;
            int   extension = 0;

            bool refutation_move = (ss().killer1 == m || ss().killer2 == m);

            if (is_quiet && skip_quiets) continue;

            // prune only once a move avoids being mated
            if (!is_root && best_score > MATED_IN_MAX_PLY) {
                const int reduction =
                    m_cache.lmr.at(as_int<Usize>(is_quiet)).at(std::min(depth, MAX_PLY - 1)).at(std::min(move_count, MAX_MOVES - 1));
                const int lmr_depth = std::max(0, depth - reduction);

                if (is_quiet) {
                    if (!in_check && !is_pv && depth <= sp.lmp_depth &&
                        (int)explored_quiets.size() > m_cache.lmp.at(as_int<Usize>(improving)).at(depth)) {
                        skip_quiets = true;
                        continue;
                    }

                    if (lmr_depth < sp.history_prune_lmr_depth && !refutation_move && s < -sp.history_prune_margin * depth) {
                        continue;
                    }

                    if (!in_check && lmr_depth <= sp.fp_depth &&
                        ss().static_eval + sp.fp_base + sp.fp_mult * lmr_depth <= alpha) {
                        skip_quiets = true;
                        continue;
                    }

                    if (lmr_depth <= sp.see_quiet_depth && see(ss().position(), m) < -sp.see_quiet_margin * lmr_depth) {
                        continue;
                    }

                } else {
                    if (depth <= sp.see_capture_depth && see(ss().position(), m) < -sp.see_capture_margin * depth * depth) {
                        continue;
                    }
                }
            }

            if (!is_root && tt_hit.has_value() && depth >= (sp.singular_depth + as_int(is_pv)) && (m == tt_move) && tt_hit->bound == TT::LOWER &&
                abs(tt_score) < MATE && tt_hit->depth >= depth - sp.singular_tt_depth_margin && ss().excluded == Move::none()) {
                int singular_beta  = tt_score - depth;
                int singular_depth = (depth - 1) / 2;

                ss().excluded      = tt_move;
                int singular_score = Negamax(singular_depth, singular_beta - 1, singular_beta, cutnode);
                ss().excluded      = Move::none();

                if (singular_score < singular_beta && ss().single_extensions < sp.singular_max_single) {
                    extension = 1;
                    ss().single_extensions++;
                    if (!is_pv && singular_score < singular_beta - sp.singular_double_margin && ss().double_extensions < sp.singular_max_double) {
                        extension = 2;
                        ss().double_extensions++;
                    }
                } else if (singular_beta >= beta) {
                    return singular_beta;
                } else if (tt_score >= beta) {
                    extension = -2;
                } else if (tt_score <= singular_score || cutnode) {
                    extension = -1;
                }
            }

            int new_depth = depth + extension;

            const uint64_t nodes_before = m_statistics.nodes;
            do_move(m);
            m_tt->prefetch(ss().position->hash());
            move_count++;

            explored.push_back({m, false, false, 0});

            // the first move of a PV node goes straight to the full-window search
            bool do_full_search = !is_pv || move_count > 1;

            if (!in_check && do_full_search && depth >= 3 && move_count > (2 + 2 * as_int(is_pv))) {
                int reduction =
                    m_cache.lmr.at(as_int<Usize>(is_quiet)).at(std::min(depth, MAX_PLY - 1)).at(std::min(move_count, MAX_MOVES - 1));

                reduction += as_int(!improving);
                reduction += sp.lmr_cutnode * as_int(cutnode);
                reduction -= as_int(is_pv);
                reduction -= as_int(ss().position->in_check(ss().position->side_to_move()));
                reduction += as_int(is_quiet);

                reduction -= is_quiet ? refutation_move ? 2 : s / sp.lmr_history_div : 0;

                reduction = std::min(depth - 1, std::max(1, reduction));

                score = -Negamax(new_depth - reduction, -alpha - 1, -alpha, true);

                do_full_search = score > alpha && reduction != 1;

                bool deeper = score > best_score + sp.lmr_deeper_base + sp.lmr_deeper_mult * (new_depth - reduction);
                new_depth += as_int(deeper);
            }

            if (do_full_search) {
                score = -Negamax(new_depth - 1, -alpha - 1, -alpha, !cutnode);
            }

            if (is_pv && (move_count == 1 || (score > alpha && score < beta))) {
                score = -Negamax(new_depth - 1, -beta, -alpha, false);
            }

            undo_move();

            if (is_root) {
                m_root_move_nodes[m.raw() & 0xFFF] += m_statistics.nodes - nodes_before;
            }

            if (m_tm->should_stop()) {
                if (!is_root) return 0;
                break; // keep the best of the moves fully searched at the root
            }

            if (score > best_score) {
                explored.back().score = score;
                best_score            = score;
                local_best_move       = m;
                if (score > alpha) {
                    explored.back().alpha_raise = true;
                    alpha                       = score;
                    if (is_pv) update_pv(m);

                    if (alpha >= beta) {
                        explored.back().beta_cutoff = true;
                        if (is_quiet) {
                            if (ss().killer1 != m) {
                                ss().killer2 = ss().killer1;
                                ss().killer1 = m;
                            }
                        }
                        break;
                    }
                }
            }
        }

        if (move_count == 0) {
            best_score = ss().excluded != Move::none() ? alpha : in_check ? mated_in(ply()) : 0;
        }

        {

            // a move that raised alpha gets a bonus, the moves of its kind tried before it a malus
            if (local_best_move != Move::none() && best_score > alpha_org) {
                const int bonus = std::clamp(sp.hist_bonus_mult * depth - sp.hist_bonus_base, 0, sp.hist_bonus_max);
                const int malus = std::clamp(sp.hist_malus_mult * depth - sp.hist_malus_base, 0, sp.hist_malus_max);
                const Position& p = pos();

                const auto update_quiet = [this, &p](const Move m, const int value) {
                    ss().history->at(p, m) << value;
                    if (ss().continuation_history != nullptr) ss().continuation_history->at(p, m) << value;
                    if (ss().prev != nullptr && ss().prev->continuation_history != nullptr)
                        ss().prev->continuation_history->at(p, m) << value;
                };

                if (p.is_quiet(local_best_move)) {
                    update_quiet(local_best_move, bonus);
                    for (const auto& e : explored_quiets) {
                        if (e.move != local_best_move) update_quiet(e.move, -malus);
                    }
                } else if (p.is_capture(local_best_move)) {
                    ss().capture_history->at(p, local_best_move) << bonus;
                }
                for (const auto& e : explored_tacticals) {
                    if (e.move != local_best_move && p.is_capture(e.move)) ss().capture_history->at(p, e.move) << -malus;
                }
            }
        }

        TT::Bound bound = (best_score >= beta)                  ? TT::LOWER
                          : (best_score <= alpha_org || !is_pv) ? TT::UPPER
                                                                : TT::EXACT;
        if (ss().excluded == Move::none() && !m_tm->should_stop())
            m_tt->store(ss().position->hash(),
                        static_cast<uint16_t>(depth),
                        static_cast<int16_t>(TT::store_score(best_score, ply())),
                        bound,
                        local_best_move,
                        static_cast<int16_t>(ss().raw_eval));

        if (alpha != alpha_org && ss().excluded == Move::none()) {
            ss().best_move = local_best_move;
        }

        if (!in_check && ss().excluded == Move::none() && !m_tm->should_stop() &&
            (local_best_move == Move::none() || !pos->is_capture(local_best_move)) &&
            !(bound == TT::LOWER && best_score <= ss().static_eval) &&
            !(bound == TT::UPPER && best_score >= ss().static_eval) && std::abs(best_score) < MATE_IN_MAX_PLY) {
            m_correction->update(pos(), depth, best_score - ss().static_eval);
        }

        return best_score;
    }

    inline int
    SearchThread::QSearch(int alpha, int beta) {
        m_statistics.nodes++;
        ss().pv_len = 0;
        if (m_thread_id == 0 && (m_statistics.nodes & 1023) == 0) m_tm->update_time();

        const bool              is_pv     = beta - alpha > 1;
        const int               alpha_org = alpha;
        const bool              in_check  = ss().position->in_check(ss().position->side_to_move());
        const Positions::Handle pos       = ss().position;

        // the deepest node must not make a move (the search stack has MAX_PLY nodes)
        if (ply() >= MAX_PLY - 1) return evaluate();
        if (is_draw()) return 0;

        const auto tt_hit   = m_tt->probe(ss().position->hash());
        const Move tt_move  = tt_hit.has_value() ? tt_hit->move : Move::none();
        const int  tt_score = tt_hit.has_value() ? TT::read_score(tt_hit->score, ply()) : 0;
        if (!is_pv && tt_hit.has_value()) {
            if (tt_hit->bound == TT::EXACT || (tt_hit->bound == TT::LOWER && tt_score >= beta) ||
                (tt_hit->bound == TT::UPPER && tt_score <= alpha)) {
                return tt_score;
            }
        }

        // in check every evasion is searched and there is no stand pat
        int stand_pat = -INF;
        int best_eval = -INF;
        if (!in_check) {
            ss().raw_eval = tt_hit.has_value() ? tt_hit->static_eval : evaluate();
            stand_pat     = m_correction->correct(pos(), ss().raw_eval);
            if (stand_pat >= beta) return stand_pat;
            if (stand_pat > alpha) alpha = stand_pat;
            best_eval = stand_pat;
        }
        ss().static_eval = in_check ? 0 : stand_pat;
        if (in_check) ss().raw_eval = 0;

        MoveSelector selector{MoveSelector::Stage::QSearch, ss(), m_parameters.scoring_parameters, !in_check, tt_move};

        Move best_move  = Move::none();
        int  move_count = 0;

        while (const auto pick = selector.next()) {
            const auto [m, s] = *pick;
            // skip losing captures once two moves were searched
            if (!in_check && s < selector.params().good_capture && move_count > 1) {
                continue;
            }

            // a capture that cannot bring the score back to alpha even with a margin
            if (!in_check && m.type_of() != PROMOTION && pos->is_capture(m)) {
                const int futility = stand_pat + piece_value(pos->captured_by_move(m)) + m_parameters.qs_delta_margin;
                if (futility <= alpha) {
                    best_eval = std::max(best_eval, futility);
                    continue;
                }
            }

            do_move(m);
            m_tt->prefetch(ss().position->hash());
            move_count++;

            const int score = -QSearch(-beta, -alpha);

            undo_move();

            if (m_tm->should_stop()) {
                return 0;
            }

            if (score > best_eval) {
                best_eval = score;
                best_move = m;
                if (score > alpha) {
                    alpha = score;
                    if (alpha >= beta) break;
                }
            }
        }

        if (move_count == 0 && in_check) {
            return mated_in(ply());
        }

        const TT::Bound bound = best_eval >= beta ? TT::LOWER : best_eval > alpha_org ? TT::EXACT : TT::UPPER;
        m_tt->store(ss().position->hash(),
                    0,
                    static_cast<int16_t>(TT::store_score(best_eval, ply())),
                    bound,
                    best_move,
                    static_cast<int16_t>(ss().raw_eval));

        return best_eval;
    }

    struct SearchThreadHandler {
        std::size_t m_nb_threads;
        std::vector<std::unique_ptr<SearchThread>> threads{};
        std::vector<std::jthread>                  workers{};

        TimeManager m_tm{};
        TT*         m_tt{};
        Position    m_root{};
        // kept between searches: per thread histories and networks, the tables of the parameters
        std::vector<std::unique_ptr<Histories>>     m_histories{};
        std::vector<std::shared_ptr<nnue::Network>> m_networks{};
        uint64_t                                    m_network_version{0};
        std::unique_ptr<SearchThread::Cache>        m_cache{};
        SearchThread::Parameters                    m_cache_params{};

        void
        clear_histories() {
            for (const auto& h : m_histories) h->clear();
        }

        void
        set(const size_t                                numThreads,
            const SearchThread::Parameters&             params,
            const TimeManager::Params&                  tm_params,
            const TimeManager::UCIConstraints&          tm_constraints,
            TT*                                         tt,
            const Positions&                            pos,
            const nnue::NetworkHandle& network) {
            m_nb_threads = numThreads;
            threads.clear();
            threads.reserve(m_nb_threads);
            workers.clear();
            workers.reserve(m_nb_threads);
            m_tm.configure(tm_params, pos.last().side_to_move(), tm_constraints);
            m_tt = tt;
            m_root = pos.last();
            while (m_histories.size() < m_nb_threads) {
                m_histories.emplace_back(std::make_unique<Histories>());
            }
            for (const auto& h : m_histories) h->clear_move_ordering();

            if (m_network_version != network.version()) {
                m_networks.clear();
                m_network_version = network.version();
            }
            while (m_networks.size() < m_nb_threads) {
                m_networks.emplace_back(network.get());
            }
            if (m_cache == nullptr || !(m_cache_params == params)) {
                m_cache        = SearchThread::make_cache(params);
                m_cache_params = params;
            }

            for (size_t i = 0; i < m_nb_threads; i++) {
                threads.emplace_back(std::make_unique<SearchThread>(
                    params, i, &m_tm, tt, *m_histories[i], *m_cache, pos, m_networks[i]));
            }
        }

        std::pair<uint64_t, uint64_t>
        start(const std::function<void()>& cb) {
            workers.clear();
            m_tt->new_generation();

            // a timed search of a tablebase position plays the move the DTZ tables give
            if (m_tm.has_time_limit() && !m_tm.is_pondering()) {
                if (const auto tb = probe_root(m_root); tb.has_value()) {
                    const int score = tb->wdl == TbWdl::Win ? WIN_TB : tb->wdl == TbWdl::Loss ? LOSS_TB : 0;
                    fmt::println(stdout, "info depth 1 score cp {} nodes 0 tbhits 1 pv {}", score, uci::text(tb->move));
                    threads.clear();
                    cb();
                    fmt::println(stdout, "bestmove {}", uci::text(tb->move));
                    std::fflush(stdout);
                    return {0, 0};
                }
            }


            for (const auto& thread : threads) {
                auto t = thread.get();
                workers.emplace_back([t]() {
                    t->IterativeDeepening();
                });
            }

            for (auto& w : workers) {
                w.join();
            }
            // UCI: no bestmove while pondering, even when the search ended by itself
            while (m_tm.is_pondering()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }

            const SearchThread* best     = best_thread();
            Move                bestmove = best != nullptr ? best->root_best_move : Move::none();
            Move                ponder   = Move::none();
            if (best != nullptr && best->root_pv.size() >= 2 && best->root_pv.front() == bestmove) {
                ponder = best->root_pv[1];
            }
            std::pair<uint64_t, uint64_t> res{get_total_nodes(), m_tm.elapsed_ms() * m_nb_threads};

            threads.clear();
            workers.clear();

            cb();
            // UCI requires a bestmove even when the search found none (stopped early, mate, stalemate)
            if (bestmove == Move::none()) {
                const auto legal = legal_moves(m_root);
                bestmove         = legal.empty() ? Move::none() : legal.front();
                ponder           = Move::none();
            }
            if (bestmove == Move::none()) {
                fmt::println(stdout, "bestmove 0000");
            } else if (ponder != Move::none()) {
                fmt::println(stdout, "bestmove {} ponder {}", uci::text(bestmove), uci::text(ponder));
            } else {
                fmt::println(stdout, "bestmove {}", uci::text(bestmove));
            }
            std::fflush(stdout);

            return res;
        }

        // Each finished thread votes for its move, weighted by its depth and by how much its score
        // beats the worst one; a mate found by any thread wins.
        [[nodiscard]] const SearchThread*
        best_thread() const {
            if (threads.empty()) return nullptr;
            const SearchThread* best = threads.front().get();
            if (m_nb_threads == 1) {
                return best;
            }

            int min_score = INF;
            for (const auto& t : threads) {
                if (t->completed_depth > 0) min_score = std::min(min_score, t->root_score);
            }

            std::unordered_map<Move, int64_t> votes;
            for (const auto& t : threads) {
                if (t->completed_depth == 0) continue;
                votes[t->root_best_move] += static_cast<int64_t>(t->root_score - min_score + 14) * t->completed_depth;
            }

            for (const auto& t : threads) {
                if (t->completed_depth == 0 || t->root_best_move == Move::none()) continue;
                if (best->completed_depth == 0 || best->root_best_move == Move::none()) {
                    best = t.get();
                } else if (t->root_score >= MATE_IN_MAX_PLY || best->root_score >= MATE_IN_MAX_PLY) {
                    if (t->root_score > best->root_score) best = t.get();
                } else if (votes[t->root_best_move] > votes[best->root_best_move]) {
                    best = t.get();
                }
            }
            return best;
        }

        [[nodiscard]] uint64_t
        get_total_nodes() const {
            uint64_t total = 0;
            for (const auto& t : threads) total += t->m_statistics.nodes;
            return total;
        }

        void
        stop_all() {
            m_tm.end_ponder();
            m_tm.stop();
        }

        void
        ponderhit() {
            m_tm.ponderhit();
        }
    };
} // namespace chepp

#endif // SEARCHER_H
