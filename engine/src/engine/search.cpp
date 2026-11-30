#include "search.h"

#include <algorithm>
#include <thread>
#include <unordered_map>

namespace chepp {
    void
    SearchThread::iterative_deepening() {
        m_statistics.t_start = std::chrono::high_resolution_clock::now();
        Move prev_best       = Move::none();
        int  stability       = 0;
        bool easy_checked    = false;
        bool easy            = false;

        const int n_legal = m_root_moves.empty() ? static_cast<int>(legal_moves(m_search_stack[0].position()).size())
                                                 : static_cast<int>(m_root_moves.size());
        const int n_lines = m_thread_id == 0 ? std::clamp(m_parameters.multipv, 1, std::max(n_legal, 1)) : 1;

        struct Line {
            Move              move;
            int               score;
            std::vector<Move> pv;
        };
        std::vector<int>  prev_evals(static_cast<size_t>(n_lines), evaluate());
        std::vector<Line> lines;

        const int max_depth = std::min(m_tm.depth_limit(), MAX_PLY - 1);
        for (int depth = 1; depth <= max_depth && !m_tm.should_stop(); ++depth) {
            m_root_excluded.clear();
            lines.clear();
            m_statistics.seldepth = 0;
            for (int k = 0; k < n_lines; ++k) {
                if (k > 0) m_search_stack[0].best_move = Move::none();
                const int eval = aspiration_window(depth, prev_evals[static_cast<size_t>(k)], k == 0);
                assert(eval > -INF && eval < INF);
                if (m_tm.should_stop()) break;

                const SearchStack::Node& root = m_search_stack[0];
                if (root.best_move == Move::none()) break;
                std::vector<Move> pv{root.best_move};
                if (root.pv_len > 0 && root.pv[0] == root.best_move) pv.assign(root.pv.begin(), root.pv.begin() + root.pv_len);
                lines.push_back({root.best_move, eval, std::move(pv)});
                m_root_excluded.push_back(root.best_move);
            }
            m_root_excluded.clear();

            if (m_tm.should_stop() || lines.empty()) { // the iteration was cut short, its result is discarded
                break;
            }
            // the first line is the move played; the others are shown best first
            std::stable_sort(lines.begin() + 1, lines.end(), [](const Line& x, const Line& y) { return x.score > y.score; });
            const int eval       = lines.front().score;
            const int score_drop = prev_evals.front() - eval;
            for (size_t k = 0; k < lines.size(); ++k) prev_evals[k] = lines[k].score;
            m_completed_depth = depth;
            m_root_score      = eval;

            stability     = m_root_best_move == prev_best ? std::min(stability + 1, 4) : 0;
            prev_best     = m_root_best_move;

            if (m_thread_id == 0) {
                const auto elapsed = std::max<int64_t>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::high_resolution_clock::now() - m_statistics.t_start)
                        .count(),
                    1);
                const uint64_t nodes = std::max(m_tm.nodes(), m_statistics.nodes);
                for (size_t k = 0; k < lines.size(); ++k) {
                    fmt::println(stdout,
                                 "info depth {} seldepth {} multipv {} score {} nodes {} nps {} hashfull {} tbhits {} time {} pv {}",
                                 depth,
                                 std::max(m_statistics.seldepth, depth),
                                 k + 1,
                                 format_score(lines[k].score),
                                 nodes,
                                 nodes * 1000 / static_cast<uint64_t>(elapsed),
                                 m_tt.hashfull(),
                                 m_statistics.tb_hits,
                                 elapsed,
                                 format_pv_line(lines[k].pv));
                }
                std::fflush(stdout);

                const TimeManager::Params& tp = m_tm.params();
                if (!easy_checked && m_tm.has_time_limit() && m_parameters.multipv == 1 && depth >= tp.easy_depth &&
                    stability >= 2) {
                    easy_checked = true;
                    easy         = is_easy_move(depth, eval);
                }
                // the next iteration usually costs more than all previous ones: do not start it late
                const double start_limit = time_scale(depth, stability, score_drop, easy) * tp.iter_start_pct / 100.0;
                if (m_tm.soft_limit_reached(start_limit)) {
                    m_tm.stop();
                }
                // go mate: done once a mate within the asked number of moves is found
                if (m_tm.mate_limit() > 0 && eval >= MATE_IN_MAX_PLY && (MATE - eval + 1) / 2 <= m_tm.mate_limit()) {
                    m_tm.release();
                    m_tm.stop();
                }
            }
        }
        if (m_thread_id == 0) {
            m_tm.stop();
        }
    }

    double
    SearchThread::time_scale(const int depth, const int stability, const int score_drop, const bool easy) const {
        const TimeManager::Params& p = m_tm.params();
        if (depth < p.scale_min_depth || m_root_best_move == Move::none()) {
            return 1.0;
        }
        const double best_nodes = static_cast<double>(m_root_move_nodes[m_root_best_move.raw() & 0xFFF]);
        const double fraction   = best_nodes / static_cast<double>(std::max<uint64_t>(m_statistics.nodes, 1));
        const double node_scale = (p.node_base / 100.0 - fraction) * (p.node_mult / 100.0);
        const double drop_scale =
            std::clamp(1.0 + static_cast<double>(score_drop) / p.drop_div, p.drop_min / 100.0, p.drop_max / 100.0);

        const double easy_scale = easy ? p.easy_pct / 100.0 : 1.0;
        return p.stability_pct[static_cast<size_t>(stability)] / 100.0 * node_scale * drop_scale * easy_scale;
    }

    // Whether every root move other than the best one is worse by the easy margin, from a search at
    // half the depth with the best move left out.
    bool
    SearchThread::is_easy_move(const int depth, const int score) {
        if (std::abs(score) >= MATE_IN_MAX_PLY) return false;
        const int beta = score - m_tm.params().easy_margin;
        m_root_excluded.assign(1, m_root_best_move);
        const int value = negamax(depth / 2, beta - 1, beta, false);
        m_root_excluded.clear();
        return !m_tm.should_stop() && value < beta;
    }

    void
    SearchThread::set_root_best() {
        const SearchStack::Node& root = m_search_stack[0];
        m_root_best_move                = root.best_move;
        if (root.pv_len > 0 && root.pv[0] == root.best_move) {
            m_root_pv.assign(root.pv.begin(), root.pv.begin() + root.pv_len);
        } else {
            m_root_pv.assign(1, root.best_move);
        }
    }

    void
    SearchThread::update_pv(const Move move) {
        SearchStack::Node&       node  = ss();
        const SearchStack::Node& child = m_search_stack.child();
        node.pv[0]        = move;
        const int n       = std::min(child.pv_len, MAX_PLY - 1);
        std::copy_n(child.pv.begin(), n, node.pv.begin() + 1);
        node.pv_len = n + 1;
    }

    // primary: the first line, whose best move is the thread's result
    int
    SearchThread::aspiration_window(const int depth, const int prev_eval, const bool primary) {
        if (depth < m_parameters.asp_depth) {
            const int eval = negamax(depth, -INF_SCORE, INF_SCORE, false);
            if (primary && (!m_tm.should_stop() || m_root_best_move == Move::none())) {
                set_root_best();
            }
            return eval;
        }

        int window = m_parameters.asp_window;
        int alpha  = prev_eval - window;
        int beta   = prev_eval + window;

        int eval = negamax(depth, alpha, beta, false);

        if (m_tm.should_stop()) {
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

            eval = negamax(depth, alpha, beta, false);
            if (m_tm.should_stop()) {
                return eval;
            }
        }

        if (primary) set_root_best();
        return eval;
    }

    int
    SearchThread::negamax(int depth, int alpha, int beta, bool cutnode) {

        // quiescence search supposed to prevent horizon effect
        if (depth <= 0) return qsearch(alpha, beta);

        ss().pv_len = 0;

        const int         alpha_org = alpha;
        const bool        is_pv     = beta - alpha > 1;
        const bool        is_root   = ply() == 0;
        // a root search that leaves out some moves (MultiPV lines, the easy move check) does not
        // describe the position: no TT cutoff or store, no correction update
        const bool        partial_root = is_root && !m_root_excluded.empty();
        const bool        in_check  = ss().position->in_check(ss().position->side_to_move());
        Positions::Handle pos       = ss().position;
        bool              improving = false;
        int               eval      = 0;

        // increase depth if we are in check
        if (in_check) {
            depth++;
        }

        count_node(ply());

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
        auto       tt_hit   = m_tt.probe(ss().position->hash());
        const Move tt_move  = tt_hit.has_value() ? tt_hit->move : Move::none();
        const int  tt_score = tt_hit.has_value() ? TT::read_score(tt_hit->score, ply()) : 0;
        if (!is_pv && !partial_root && tt_hit.has_value() && ss().excluded == Move::none() && tt_hit->depth >= depth) {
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
            ss().static_eval = eval = m_correction.correct(pos(), ss().raw_eval);
        }

        if (!is_root && ss().excluded == Move::none()) {
            if (const int tb = probe_tablebase(); tb != INVALID) {
                m_tt.store(ss().position->hash(),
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
            // razoring: far below alpha at low depth, only captures could bring the score back
            if (depth <= sp.razor_depth && eval + sp.razor_base + sp.razor_mult * depth * depth < alpha) {
                const int score = qsearch(alpha - 1, alpha);
                if (score < alpha) return score;
            }

            if (ply() >= 2 && depth < sp.rfp_depth && eval >= beta &&
                pos->occupancy().popcount() > 4 // disable when nnue uses last bucket with high evals
                && eval - ((depth - as_int(improving)) * sp.rfp_margin) - ss().prev->static_eval / sp.rfp_parent_eval_div >= beta &&
                std::abs(eval) < MATE_IN_MAX_PLY && tt_move == Move::none()) {
                return eval;
            }

            if (cutnode && ss().static_eval > (beta - sp.nmp_improving_margin * as_int(improving)) &&
                pos->occupancy(pos->side_to_move(), KNIGHT, BISHOP, ROOK, QUEEN).any() && depth >= sp.nmp_depth &&
                (!tt_hit.has_value() || tt_hit->bound == TT::LOWER || eval >= beta)) {
                if (const auto score = null_move(depth, beta, eval, cutnode); score.has_value()) return *score;
            }

            if (depth >= sp.probcut_depth && abs(beta) < MATE_IN_MAX_PLY) {
                if (const auto score = probcut(depth, beta, eval, cutnode, tt_hit, tt_move); score.has_value()) return *score;
            }
        }

        const Parameters& sp = m_parameters;
        if ((is_pv || cutnode) && depth >= sp.iir_depth && tt_move == Move::none()) {
            depth--;
        }

        int  best_score      = -INF;
        int  move_count      = 0;
        int  score           = -INF;
        Move local_best_move = Move::none();

        bool skip_quiets = false;

        MoveSelector selector{MoveSelector::Stage::Search, ss(), m_search_stack.histories(), m_parameters.scoring_parameters, false, tt_move};

        MoveList explored_quiets;    // searched, for the history malus
        MoveList explored_tacticals;

        while (const auto pick = selector.next()) {
            const auto [m, s] = *pick;
            if (m == ss().excluded) continue;
            if (is_root && ranges::find(m_root_excluded, m) != m_root_excluded.end()) continue;
            if (is_root && !m_root_moves.empty() && ranges::find(m_root_moves, m) == m_root_moves.end()) continue;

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
                int singular_score = negamax(singular_depth, singular_beta - 1, singular_beta, cutnode);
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
            if (is_root && m_thread_id == 0 && m_tm.elapsed_ms() > 3000) {
                fmt::println(stdout, "info depth {} currmove {} currmovenumber {}", depth, uci::text(m), move_count + 1);
            }
            do_move(m);
            m_tt.prefetch(ss().position->hash());
            move_count++;

            explored.push_back(m);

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

                score = -negamax(new_depth - reduction, -alpha - 1, -alpha, true);

                do_full_search = score > alpha && reduction != 1;

                bool deeper = score > best_score + sp.lmr_deeper_base + sp.lmr_deeper_mult * (new_depth - reduction);
                new_depth += as_int(deeper);
            }

            if (do_full_search) {
                score = -negamax(new_depth - 1, -alpha - 1, -alpha, !cutnode);
            }

            if (is_pv && (move_count == 1 || (score > alpha && score < beta))) {
                score = -negamax(new_depth - 1, -beta, -alpha, false);
            }

            undo_move();

            if (is_root) {
                m_root_move_nodes[m.raw() & 0xFFF] += m_statistics.nodes - nodes_before;
            }

            if (m_tm.should_stop()) {
                if (!is_root) return 0;
                break; // keep the best of the moves fully searched at the root
            }

            if (score > best_score) {
                best_score            = score;
                local_best_move       = m;
                if (score > alpha) {
                    alpha                       = score;
                    if (is_pv) update_pv(m);

                    if (alpha >= beta) {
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

        if (local_best_move != Move::none() && best_score > alpha_org) {
            update_histories(local_best_move, depth, explored_quiets, explored_tacticals);
        }

        TT::Bound bound = (best_score >= beta)                  ? TT::LOWER
                          : (best_score <= alpha_org || !is_pv) ? TT::UPPER
                                                                : TT::EXACT;
        if (ss().excluded == Move::none() && !partial_root && !m_tm.should_stop())
            m_tt.store(ss().position->hash(),
                        static_cast<uint16_t>(depth),
                        static_cast<int16_t>(TT::store_score(best_score, ply())),
                        bound,
                        local_best_move,
                        static_cast<int16_t>(ss().raw_eval));

        if (alpha != alpha_org && ss().excluded == Move::none()) {
            ss().best_move = local_best_move;
        }

        if (!in_check && ss().excluded == Move::none() && !partial_root && !m_tm.should_stop() &&
            (local_best_move == Move::none() || !pos->is_capture(local_best_move)) &&
            !(bound == TT::LOWER && best_score <= ss().static_eval) &&
            !(bound == TT::UPPER && best_score >= ss().static_eval) && std::abs(best_score) < MATE_IN_MAX_PLY) {
            m_correction.update(pos(), depth, best_score - ss().static_eval);
        }

        return best_score;
    }

    // Null move pruning: when passing still keeps the score above beta, the node fails high.
    std::optional<int>
    SearchThread::null_move(const int depth, const int beta, const int eval, const bool cutnode) {
        const Parameters& sp = m_parameters;
        assert(ss().position->move().is_ok());
        const int reduction =
            sp.nmp_base_reduction + depth / sp.nmp_depth_div + std::clamp((eval - beta) / sp.nmp_eval_div, 0, 3);

        do_move(Move::null());
        const int score = -negamax(depth - reduction, -beta, -beta + 1, !cutnode);
        undo_move();

        if (m_tm.should_stop()) return 0;
        if (score >= beta && score < MATE_IN_MAX_PLY) return score;
        return std::nullopt;
    }

    // ProbCut: a good capture that a reduced search keeps above beta + margin makes the node fail high.
    std::optional<int>
    SearchThread::probcut(const int                       depth,
                          const int                       beta,
                          const int                       eval,
                          const bool                      cutnode,
                          const std::optional<TT::Entry>& tt_hit,
                          const Move                      tt_move) {
        const Parameters& sp    = m_parameters;
        const int         rbeta = std::min(beta + sp.probcut_margin, MATE - MAX_PLY - 1);
        if (tt_hit.has_value() && eval < rbeta && tt_hit->depth >= depth - 3) return std::nullopt;

        MoveSelector selector{MoveSelector::Stage::ProbCut, ss(), m_search_stack.histories(), sp.scoring_parameters, true, tt_move};
        while (const auto pick = selector.next()) {
            const auto [m, s] = *pick;
            if (s < selector.params().good_capture) continue;

            do_move(m);
            int score = -qsearch(-rbeta, -rbeta + 1);
            if (score >= rbeta) {
                score = -negamax(depth - sp.probcut_reduction, -rbeta, -rbeta + 1, !cutnode);
            }
            undo_move();

            if (m_tm.should_stop()) return 0;
            if (score >= rbeta) {
                m_tt.store(ss().position->hash(),
                           static_cast<uint16_t>(depth - sp.probcut_reduction + 1),
                           static_cast<int16_t>(TT::store_score(score, ply())),
                           TT::LOWER,
                           m,
                           static_cast<int16_t>(ss().raw_eval));
                return score;
            }
        }
        return std::nullopt;
    }

    // The move that raised alpha gets a bonus, the moves of its kind tried before it a malus.
    void
    SearchThread::update_histories(const Move best, const int depth, const MoveList& quiets, const MoveList& tacticals) {
        const Parameters& sp    = m_parameters;
        const int         bonus = std::clamp(sp.hist_bonus_mult * depth - sp.hist_bonus_base, 0, sp.hist_bonus_max);
        const int         malus = std::clamp(sp.hist_malus_mult * depth - sp.hist_malus_base, 0, sp.hist_malus_max);
        const Position&   p     = ss().position();
        Histories&        h     = m_search_stack.histories();

        const auto update_quiet = [&](const Move m, const int value) {
            h.quiet.at(p, m).update(value);
            if (ss().continuation_history != nullptr) ss().continuation_history->at(p, m).update(value);
            if (ss().prev != nullptr && ss().prev->continuation_history != nullptr)
                ss().prev->continuation_history->at(p, m).update(value);
        };

        if (p.is_quiet(best)) {
            update_quiet(best, bonus);
            for (const Move m : quiets) {
                if (m != best) update_quiet(m, -malus);
            }
        } else if (p.is_capture(best)) {
            h.capture.at(p, best).update(bonus);
        }
        for (const Move m : tacticals) {
            if (m != best && p.is_capture(m)) h.capture.at(p, m).update(-malus);
        }
    }

    int
    SearchThread::qsearch(int alpha, int beta) {
        count_node(ply());
        ss().pv_len = 0;

        const bool              is_pv     = beta - alpha > 1;
        const int               alpha_org = alpha;
        const bool              in_check  = ss().position->in_check(ss().position->side_to_move());
        const Positions::Handle pos       = ss().position;

        // the deepest node must not make a move (the search stack has MAX_PLY nodes)
        if (ply() >= MAX_PLY - 1) return evaluate();
        if (is_draw()) return 0;

        const auto tt_hit   = m_tt.probe(ss().position->hash());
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
            stand_pat     = m_correction.correct(pos(), ss().raw_eval);
            if (stand_pat >= beta) return stand_pat;
            if (stand_pat > alpha) alpha = stand_pat;
            best_eval = stand_pat;
        }
        ss().static_eval = in_check ? 0 : stand_pat;
        if (in_check) ss().raw_eval = 0;

        MoveSelector selector{MoveSelector::Stage::QSearch, ss(), m_search_stack.histories(), m_parameters.scoring_parameters, !in_check, tt_move};

        Move best_move  = Move::none();
        int  move_count = 0;

        while (const auto pick = selector.next()) {
            const auto [m, s] = *pick;
            // losing captures cannot raise the stand pat
            if (!in_check && s < selector.params().good_capture) {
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
            m_tt.prefetch(ss().position->hash());
            move_count++;

            const int score = -qsearch(-beta, -alpha);

            undo_move();

            if (m_tm.should_stop()) {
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
        m_tt.store(ss().position->hash(),
                    0,
                    static_cast<int16_t>(TT::store_score(best_eval, ply())),
                    bound,
                    best_move,
                    static_cast<int16_t>(ss().raw_eval));

        return best_eval;
    }

    Searcher::~Searcher() {
        stop();
        wait();
    }

    void
    Searcher::start(const Positions& pos, const SearchThread::Parameters& params, const size_t threads, const Limits& limits) {
        wait();
        prepare(pos, params, threads, limits);
        m_searching.store(true);
        m_main = std::jthread([this] {
            search_and_report();
            m_searching.store(false);
        });
    }

    uint64_t
    Searcher::run(const Positions& pos, const SearchThread::Parameters& params, const size_t threads, const Limits& limits) {
        wait();
        prepare(pos, params, threads, limits);
        m_searching.store(true);
        const uint64_t nodes = search_and_report();
        m_searching.store(false);
        return nodes;
    }

    void
    Searcher::stop() {
        m_tm.end_ponder();
        m_tm.release();
        m_tm.stop();
    }

    void
    Searcher::ponderhit() {
        m_tm.ponderhit();
    }

    void
    Searcher::wait() {
        if (m_main.joinable()) m_main.join();
    }

    void
    Searcher::clear() {
        for (const auto& state : m_states) state->histories.clear();
    }

    void
    Searcher::prepare(const Positions& pos, const SearchThread::Parameters& params, const size_t threads, const Limits& limits) {
        const size_t n = std::max<size_t>(threads, 1);
        m_tm.configure(limits.tm, pos.last().side_to_move(), limits.constraints);
        m_root = pos.last();

        if (m_network_version != m_network.version()) {
            for (const auto& state : m_states) state->network.reset();
            m_network_version = m_network.version();
        }
        while (m_states.size() < n) {
            m_states.emplace_back(std::make_unique<ThreadState>());
        }
        for (size_t i = 0; i < n; ++i) {
            ThreadState& state = *m_states[i];
            state.histories.clear_move_ordering();
            if (state.network == nullptr) state.network = m_network.get();
        }
        if (m_cache == nullptr || !(m_cache_params == params)) {
            m_cache        = SearchThread::make_cache(params);
            m_cache_params = params;
        }

        m_threads.clear();
        for (size_t i = 0; i < n; ++i) {
            m_threads.emplace_back(std::make_unique<SearchThread>(
                params, static_cast<int>(i), m_tm, m_tt, m_states[i]->histories, *m_cache, pos, m_states[i]->network));
            m_threads.back()->restrict_root(limits.searchmoves);
        }
    }

    uint64_t
    Searcher::search_and_report() {
        m_tt.new_generation();

        // a timed search of a tablebase position plays the move the DTZ tables give
        if (m_tm.has_time_limit() && !m_tm.is_pondering()) {
            if (const auto tb = probe_root(m_root); tb.has_value()) {
                const int score = tb->wdl == TbWdl::Win ? WIN_TB : tb->wdl == TbWdl::Loss ? LOSS_TB : 0;
                fmt::println(stdout, "info depth 1 score cp {} nodes 0 tbhits 1 pv {}", score, uci::text(tb->move));
                fmt::println(stdout, "bestmove {}", uci::text(tb->move));
                std::fflush(stdout);
                m_threads.clear();
                return 0;
            }
        }

        // a timed search with a single legal move has nothing to decide; when pondering, the move
        // is still only sent after ponderhit or stop
        if (m_tm.has_time_limit()) {
            if (const auto legal = legal_moves(m_root); legal.size() == 1) {
                while (m_tm.holding()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                fmt::println(stdout, "info depth 0 string only move");
                fmt::println(stdout, "bestmove {}", uci::text(legal.front()));
                std::fflush(stdout);
                m_threads.clear();
                return 0;
            }
        }

        {
            std::vector<std::jthread> workers;
            workers.reserve(m_threads.size());
            for (const auto& thread : m_threads) {
                workers.emplace_back([t = thread.get()] { t->iterative_deepening(); });
            }
        } // joins
        // UCI: no bestmove while pondering or in an infinite search, even when it ended by itself
        while (m_tm.holding()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        const SearchThread* best     = best_thread();
        Move                bestmove = best != nullptr ? best->best_move() : Move::none();
        Move                ponder   = Move::none();
        if (best != nullptr && best->pv().size() >= 2 && best->pv().front() == bestmove) {
            ponder = best->pv()[1];
        }
        uint64_t nodes = 0;
        for (const auto& t : m_threads) nodes += t->nodes();
        m_threads.clear();

        // UCI requires a bestmove even when the search found none (stopped early, mate, stalemate)
        if (bestmove == Move::none()) {
            const auto legal = legal_moves(m_root);
            const auto tt    = m_tt.probe(m_root.hash());
            if (tt.has_value() && ranges::find(legal, tt->move) != legal.end()) {
                bestmove = tt->move;
            } else {
                bestmove = legal.empty() ? Move::none() : legal.front();
            }
            ponder = Move::none();
        }
        if (bestmove == Move::none()) {
            fmt::println(stdout, "bestmove 0000");
        } else if (ponder != Move::none()) {
            fmt::println(stdout, "bestmove {} ponder {}", uci::text(bestmove), uci::text(ponder));
        } else {
            fmt::println(stdout, "bestmove {}", uci::text(bestmove));
        }
        std::fflush(stdout);
        return nodes;
    }

    const SearchThread*
    Searcher::best_thread() const {
        if (m_threads.empty()) return nullptr;
        const SearchThread* best = m_threads.front().get();
        if (m_threads.size() == 1) {
            return best;
        }

        int min_score = INF;
        for (const auto& t : m_threads) {
            if (t->depth() > 0) min_score = std::min(min_score, t->score());
        }

        std::unordered_map<Move, int64_t> votes;
        for (const auto& t : m_threads) {
            if (t->depth() == 0) continue;
            votes[t->best_move()] += static_cast<int64_t>(t->score() - min_score + 14) * t->depth();
        }

        for (const auto& t : m_threads) {
            if (t->depth() == 0 || t->best_move() == Move::none()) continue;
            if (best->depth() == 0 || best->best_move() == Move::none()) {
                best = t.get();
            } else if (t->score() >= MATE_IN_MAX_PLY || best->score() >= MATE_IN_MAX_PLY) {
                if (t->score() > best->score()) best = t.get();
            } else if (votes[t->best_move()] > votes[best->best_move()]) {
                best = t.get();
            }
        }
        return best;
    }
} // namespace chepp
