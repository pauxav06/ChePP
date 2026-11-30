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
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace chepp {
    // One thread of a search: iterative deepening from the root of its own copy of the game.
    class SearchThread {
      public:
        // values in hundredths are divided by 100 where they are used
        struct Parameters {
            int asp_depth{8};
            int asp_window{50};
            int asp_growth{2};

            int razor_depth{3};
            int razor_base{300};
            int razor_mult{250};

            int rfp_depth{9};
            int rfp_margin{77};
            int rfp_parent_eval_div{400};

            int nmp_depth{3};
            int nmp_improving_margin{76};
            int nmp_base_reduction{4};
            int nmp_depth_div{3};
            int nmp_eval_div{200};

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
            int see_quiet_margin{62};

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
            int lmr_quiet_div{334};    // hundredths
            int lmr_noisy_base{135};   // hundredths
            int lmr_noisy_div{275};    // hundredths
            int lmr_history_div{5070};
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
            f("RazorDepth", p.razor_depth, 0, 8);
            f("RazorBase", p.razor_base, 0, 1000);
            f("RazorMult", p.razor_mult, 0, 1000);
            f("RfpDepth", p.rfp_depth, 1, 16);
            f("RfpMargin", p.rfp_margin, 20, 200);
            f("RfpParentEvalDiv", p.rfp_parent_eval_div, 50, 2000);
            f("NmpDepth", p.nmp_depth, 1, 8);
            f("NmpImprovingMargin", p.nmp_improving_margin, 0, 200);
            f("NmpBaseReduction", p.nmp_base_reduction, 1, 6);
            f("NmpDepthDiv", p.nmp_depth_div, 1, 8);
            f("NmpEvalDiv", p.nmp_eval_div, 50, 1000);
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
            int                                            seldepth{0}; // of the current iteration
            std::chrono::high_resolution_clock::time_point t_start{};
        };

        explicit SearchThread(const Parameters&                           parameters,
                              const int                                   id,
                              TimeManager&                                tm,
                              TT&                                         tt,
                              Histories&                                  histories,
                              const Cache&                                cache,
                              const Positions&                            pos,
                              const std::shared_ptr<nnue::Network>& network)
            : m_thread_id(id), m_parameters(parameters), m_tm(tm), m_tt(tt), m_correction(histories.correction),
              m_cache(cache), m_search_stack(pos, network, histories) {
        }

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

        // Only these root moves are searched (go searchmoves); empty: all of them.
        void
        restrict_root(std::vector<Move> moves) {
            m_root_moves = std::move(moves);
        }

        void
        iterative_deepening();

        // the result of the last completed iteration
        [[nodiscard]] Move                     best_move() const { return m_root_best_move; }
        [[nodiscard]] const std::vector<Move>& pv() const { return m_root_pv; }
        [[nodiscard]] int                      depth() const { return m_completed_depth; }
        [[nodiscard]] int                      score() const { return m_root_score; }
        [[nodiscard]] uint64_t                 nodes() const { return m_statistics.nodes; }

      private:
        int        m_thread_id;
        Parameters m_parameters;
        // shared states
        TimeManager&       m_tm;
        TT&                m_tt;
        CorrectionHistory& m_correction;
        const Cache& m_cache;
        // thread local states
        Statistics  m_statistics;
        SearchStack m_search_stack;
        Move        m_root_best_move;
        std::vector<Move> m_root_pv{};
        std::vector<Move> m_root_excluded{}; // root moves skipped: the lines already found this iteration
        std::vector<Move> m_root_moves{};    // root moves allowed, all when empty
        int         m_completed_depth{0};
        int         m_root_score{-INF};
        std::array<uint64_t, 4096> m_root_move_nodes{};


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
        do_move(const Move move) {
            m_search_stack.do_move(move);
        }
        void
        undo_move() {
            m_search_stack.undo_move();
        }

        int32_t
        evaluate() {

            auto eval = m_search_stack.network().forward(ss().position->side_to_move());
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

        // counts a node; every 1024 the batch goes to the shared total and the main thread checks the limits
        void
        count_node(const int ply) {
            m_statistics.seldepth = std::max(m_statistics.seldepth, ply);
            if ((++m_statistics.nodes & 1023) == 0) {
                m_tm.add_nodes(1024);
                if (m_thread_id == 0) m_tm.update_time();
            }
        }

        [[nodiscard]] double
        time_scale(int depth, int stability, int score_drop, bool easy) const;

        [[nodiscard]] bool
        is_easy_move(int depth, int score);
        void
        set_root_best();

        void
        update_pv(Move move);

        int
        aspiration_window(int depth, int prev_eval, bool primary);
        int
        negamax(int depth, int alpha, int beta, bool cutnode);
        int
        qsearch(int alpha, int beta);
        void
        update_histories(Move best, int depth, const MoveList& quiets, const MoveList& tacticals);
        std::optional<int>
        null_move(int depth, int beta, int eval, bool cutnode);
        std::optional<int>
        probcut(int depth, int beta, int eval, bool cutnode, const std::optional<TT::Entry>& tt_hit, Move tt_move);
    };

    // Runs searches: owns the search threads, the clock and what each thread keeps between
    // searches. The transposition table and the network handle must outlive it. One search runs
    // at a time; start() returns at once, run() blocks.
    class Searcher {
      public:
        struct Limits {
            TimeManager::Params         tm{};
            TimeManager::UCIConstraints constraints{};
            std::vector<Move>           searchmoves{}; // empty: all moves
        };

        Searcher(TT& tt, const nnue::NetworkHandle& network) noexcept : m_tt(tt), m_network(network) {}
        ~Searcher();

        Searcher(const Searcher&)            = delete;
        Searcher& operator=(const Searcher&) = delete;

        // Searches in the background, printing info lines and then the bestmove. Waits for a
        // previous search to finish first.
        void start(const Positions& pos, const SearchThread::Parameters& params, size_t threads, const Limits& limits);

        // Searches on the calling thread, prints the bestmove and returns the nodes searched.
        uint64_t run(const Positions& pos, const SearchThread::Parameters& params, size_t threads, const Limits& limits);

        // The search ends as soon as possible; its bestmove still gets printed.
        void stop();
        void ponderhit();
        // Blocks until the running search (if any) printed its bestmove.
        void wait();
        [[nodiscard]] bool searching() const { return m_searching.load(); }

        // Forgets what the threads learned (new game). Not while searching.
        void clear();

      private:
        // kept between searches
        struct ThreadState {
            Histories                      histories{};
            std::shared_ptr<nnue::Network> network{};
        };

        void prepare(const Positions& pos, const SearchThread::Parameters& params, size_t threads, const Limits& limits);
        uint64_t search_and_report();

        // Each finished thread votes for its move, weighted by its depth and by how much its score
        // beats the worst one; a mate found by any thread wins.
        [[nodiscard]] const SearchThread* best_thread() const;

        TT&                        m_tt;
        const nnue::NetworkHandle& m_network;
        TimeManager                m_tm{};
        Position                   m_root{};

        std::vector<std::unique_ptr<ThreadState>>  m_states{};
        uint64_t                                   m_network_version{0};
        std::unique_ptr<SearchThread::Cache>       m_cache{};
        SearchThread::Parameters                   m_cache_params{};
        std::vector<std::unique_ptr<SearchThread>> m_threads{}; // of the current search

        std::atomic<bool> m_searching{false};
        std::jthread      m_main{}; // runs a search started with start()
    };
} // namespace chepp

#endif // SEARCHER_H
