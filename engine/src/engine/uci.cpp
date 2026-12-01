#include "UCI.h"

#include <random>
#include <sstream>

namespace chepp {
    Result<std::unique_ptr<UCIEngine>>
    UCIEngine::create(std::unique_ptr<nnue::NetworkHandle> network, const Options options) {
        std::unique_ptr<UCIEngine> engine{new UCIEngine(std::move(network), options)};
        if (auto ok = engine->m_tt.resize(static_cast<size_t>(engine->m_params.hash_size)); !ok) {
            return tl::unexpected{std::move(ok.error())};
        }
        if (auto ok = engine->m_pos.set_fen<true>(start_fen); !ok) {
            return tl::unexpected{std::move(ok.error())};
        }
        return engine;
    }

    UCIEngine::UCIEngine(std::unique_ptr<nnue::NetworkHandle> network, const Options options)
        : m_network(std::move(network)), m_searcher(m_tt, *m_network) {
        const bool enable_tuning = options.enable_tuning;
        m_param_handler.add<EngineParamSpin>("Hash", m_params.hash_size, 64, 1, 65536, [this] {
            return m_tt.resize(static_cast<size_t>(m_params.hash_size));
        });
        m_param_handler.add<EngineParamSpin>(
            "Threads", m_params.threads, 1, 1, std::thread::hardware_concurrency());
        m_param_handler.add<EngineParamSpin>("MultiPV", m_params.tunables.multipv, 1, 1, MAX_MOVES);
        m_param_handler.add<EngineParamCheck>("Ponder", m_params.ponder, false);
        m_param_handler.add<EngineParamSpin>("Move Overhead", m_params.tm.safety_margin, 50, 0, 5000);
        m_param_handler.add<EngineParamString>("SyzygyPath", m_params.tb_path, "", [this] {
            if (auto ok = init_tb(m_params.tb_path); !ok) return ok;
            if (!m_params.tb_path.empty()) {
                fmt::println(stdout, "info string tablebases loaded, up to {} pieces", tb_max_pieces());
            }
            return Result<void>{};
        });
        m_param_handler.add<EngineParamButton>("Clear Hash", [this] {
            m_tt.reset();
            return Result<void>{};
        });
        m_param_handler.add<EngineParamButton>("Tune", [this] {
            return m_network->tune_sync(capture_samples()) ? Result<void>{} : fail(Errc::OptionFailed, "kernel tuning");
        });
        m_param_handler.add<EngineParamCheck>("Auto Tune", m_params.auto_tune, false, [this] {
            if (!m_params.auto_tune) return Result<void>{};
            return m_network->tune_sync(capture_samples()) ? Result<void>{} : fail(Errc::OptionFailed, "kernel tuning");
        });
        m_param_handler.add<EngineParamButton>("Tune Async", [this] {
            return m_network->tune(capture_samples()) ? Result<void>{} : fail(Errc::OptionFailed, "kernel tuning");
        });
        if (enable_tuning) {
            const auto add_spin = [this](const char* name, int& value, const int min, const int max) {
                m_param_handler.add<EngineParamSpin>(name, value, value, min, max);
            };
            SearchThread::for_each_tunable(m_params.tunables, add_spin);
            add_spin("TmMovesToGo", m_params.tm.moves_to_go, 5, 60);
            add_spin("TmIncPct", m_params.tm.inc_pct, 0, 100);
            add_spin("TmHardMult", m_params.tm.hard_mult, 1, 10);
            add_spin("TmHardMaxPct", m_params.tm.hard_max_pct, 10, 80);
            add_spin("TmScaleMinDepth", m_params.tm.scale_min_depth, 1, 20);
            add_spin("TmIterStartPct", m_params.tm.iter_start_pct, 20, 150);
            add_spin("TmEasyDepth", m_params.tm.easy_depth, 4, 20);
            add_spin("TmEasyMargin", m_params.tm.easy_margin, 30, 600);
            add_spin("TmEasyPct", m_params.tm.easy_pct, 10, 100);
            for (size_t i = 0; i < m_params.tm.stability_pct.size(); ++i) {
                m_param_handler.add<EngineParamSpin>(fmt::format("TmStability{}", i), m_params.tm.stability_pct[i],
                                                     m_params.tm.stability_pct[i], 20, 400);
            }
            add_spin("TmNodeBase", m_params.tm.node_base, 100, 300);
            add_spin("TmNodeMult", m_params.tm.node_mult, 20, 300);
            add_spin("TmDropDiv", m_params.tm.drop_div, 20, 1000);
            add_spin("TmDropMin", m_params.tm.drop_min, 20, 100);
            add_spin("TmDropMax", m_params.tm.drop_max, 100, 400);
        }
    }

    void
    UCIEngine::uci() const {
        fmt::println("id name ChePP");
        fmt::println("id author pauxav06");
        m_param_handler.print_uci_options(stdout);
        fmt::println("uciok");
    }

    void
    UCIEngine::isready() const {
        fmt::println(stdout, "readyok");
    }

    void
    UCIEngine::ucinewgame() {
        if (m_searcher.searching()) {
            fmt::println(stdout, "info string ucinewgame ignored during a search");
            return;
        }
        m_tt.reset();
        m_searcher.clear();
        m_pos.clear();
        m_pos.set_fen(start_fen);
    }

    Result<std::vector<Move>>
    UCIEngine::parse_moves(std::istringstream& iss, Position& movegen) {
        std::string       token;
        std::vector<Move> moves{};
        while (iss >> token) {
            auto move = uci::parse<Move>(token,
                                         uci::MoveContext{.pieces          = movegen.pieces(),
                                                          .ep_square       = movegen.ep_square(),
                                                          .castling_rights = movegen.castling_rights()});
            if (!move.has_value()) {
                return tl::unexpected(move.error());
            }
            if (!is_legal_move(movegen, *move)) {
                return fail(Errc::IllegalMove, token);
            }
            moves.push_back(*move);
            movegen.do_move(*move);
        }
        return moves;
    }

    void
    UCIEngine::position(const std::string& cmd) {
        std::istringstream iss(cmd);
        std::string        token;
        iss >> token;
        assert(token == "position");

        std::string type;
        iss >> type;
        std::vector<Move> moves;
        std::string       fen;

        if (type == "startpos") {
            fen = std::string(start_fen);
        } else if (type == "fen") {
            std::string part;
            for (int i = 0; i < 6 && iss >> part; ++i) {
                if (i > 0) fen += " ";
                fen += part;
            }
        }
        auto movegen{uci::parse<Fen>(fen).and_then(&Position::from_fen)};

        if (!movegen.has_value()) {
            fmt::println(stdout, "info string error: {}", movegen.error());
            return;
        }
        if (iss >> token && token == "moves") {
            auto err = parse_moves(iss, *movegen);
            if (!err.has_value()) {
                fmt::println(stdout, "info string error: {}", err.error());
                return;
            }
            moves = *err;
        }

        Positions temp{};
        if (auto err = temp.set_fen<true>(fen, moves); !err) {
            fmt::println(stdout, "info string error: {}", err.error());
            return;
        }
        m_pos = temp;
    }

    void
    UCIEngine::go(const std::string& cmd) {
        TimeManager::UCIConstraints constraints;
        std::vector<Move>           searchmoves;
        std::istringstream          iss(cmd);
        std::string                 token;
        bool                        in_searchmoves = false;

        static constexpr std::array<std::string_view, 12> keywords{
            "searchmoves", "ponder", "wtime", "btime", "winc", "binc", "movestogo", "depth", "nodes", "mate", "movetime", "infinite"};

        while (iss >> token) {
            if (in_searchmoves && ranges::find(keywords, token) == keywords.end()) {
                const Position& pos  = m_pos.last();
                const auto      move = uci::parse<Move>(token,
                                                   uci::MoveContext{.pieces          = pos.pieces(),
                                                                    .ep_square       = pos.ep_square(),
                                                                    .castling_rights = pos.castling_rights()});
                if (move.has_value() && is_legal_move(pos, *move)) {
                    searchmoves.push_back(*move);
                } else {
                    fmt::println(stdout, "info string ignoring searchmove {}", token);
                }
                continue;
            }
            in_searchmoves = token == "searchmoves";
            if (token == "wtime")
                iss >> constraints.time[idx(WHITE)];
            else if (token == "btime")
                iss >> constraints.time[idx(BLACK)];
            else if (token == "winc")
                iss >> constraints.inc[idx(WHITE)];
            else if (token == "binc")
                iss >> constraints.inc[idx(BLACK)];
            else if (token == "movestogo")
                iss >> constraints.moves_to_go;
            else if (token == "depth") {
                iss >> constraints.depth;
            } else if (token == "movetime") {
                iss >> constraints.move_time;
            } else if (token == "ponder") {
                constraints.ponder = true;
            } else if (token == "nodes") {
                iss >> constraints.nodes;
            } else if (token == "mate") {
                iss >> constraints.mate;
            } else if (token == "infinite") {
                constraints.infinite = true;
            }
        }

        // waits for a search that was told to stop and may still be printing its bestmove
        m_searcher.start(m_pos, m_params.tunables, static_cast<size_t>(m_params.threads), {m_params.tm, constraints, searchmoves});
    }

    void
    UCIEngine::eval() const {
        using namespace chepp::nnue;
        fmt::println(stdout, "{}", to_diagram(m_pos.last()));
        auto network = m_network->get();
        network->init(m_pos.last());
        fmt::println(stdout, "Evaluation for {} (cp):", uci::text(m_pos.last().side_to_move()));
        network->dbg_uci(m_pos.last().side_to_move());
    }

    void
    UCIEngine::print_nnue() const {
        m_network->print();
    }

    namespace {
        constexpr std::array<std::string_view, 8> bench_fens{
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "6k1/ppp2p2/2p5/4Pqbb/2P4p/1P2Q2P/P4BPK/4N3 w - - 0 33",
            "2r3k1/1pqnbp2/p1rp1np1/P2Np1Bp/4P2P/1N1R1PP1/1PPRQ1K1/8 b - - 23 39",
            "8/4Q3/2p5/2k2p2/p3p3/1bq3PP/rr4N1/5B1K b - - 17 57",
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        };
    } // namespace

    std::optional<uint64_t>
    UCIEngine::search_bench(const int depth) {
        uint64_t nodes = 0;
        for (const std::string_view fen : bench_fens) {
            ucinewgame();
            if (!m_pos.set_fen<true>(std::string{fen})) {
                fmt::println(stdout, "info string error: bad bench fen {}", fen);
                return std::nullopt;
            }
            TimeManager::UCIConstraints constraints;
            constraints.depth = depth;
            nodes += m_searcher.run(m_pos, m_params.tunables, 1, {m_params.tm, constraints, {}});
        }
        ucinewgame();
        return nodes;
    }

    void
    UCIEngine::bench(const int depth) {
        if (m_searcher.searching()) {
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        const auto nodes = search_bench(depth);
        if (!nodes) {
            return;
        }
        const auto time = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count());
        fmt::println(stdout, "{} nodes {} nps", *nodes, *nodes * 1000 / std::max<uint64_t>(time, 1));
        std::fflush(stdout);
    }

    nnue::LayerSamples
    UCIEngine::capture_samples() {
        nnue::LayerSamples samples{};
        m_network->capture(&samples);
        static_cast<void>(search_bench(9));
        m_network->capture(nullptr);
        return samples;
    }

    void
    UCIEngine::stop() {
        m_searcher.stop();
    }

    void
    UCIEngine::handle_command(const std::string& line) {
        if (line == "uci") {
            uci();
        } else if (line == "isready") {
            isready();
        } else if (line == "ucinewgame") {
            ucinewgame();
        } else if (line.rfind("position", 0) == 0) {
            position(line);
        } else if (line.rfind("go", 0) == 0) {
            go(line);
        } else if (line.rfind("setoption", 0) == 0) {
            if (m_searcher.searching()) {
                fmt::println(stdout, "info string options cannot change during a search");
            } else if (auto ok = m_param_handler.handle_setoption(line); !ok)
                fmt::println(stdout, "info string error: {}", ok.error());
        } else if (line == "evaluate" || line == "eval") {
            eval();
        } else if (line == "bench" || line.rfind("bench ", 0) == 0) {
            const int depth = line.size() > 6 ? std::atoi(line.c_str() + 6) : 12;
            bench(depth > 0 ? depth : 12);
        } else if (line == "print") {
            fmt::println(stdout, "{}", to_diagram(m_pos.last()));
        } else if (line == "print-nnue") {
            print_nnue();
        } else if (line.rfind("debug", 0) == 0 || line.rfind("register", 0) == 0) {
            // accepted, nothing to do
        } else if (line == "stop") {
            stop();
        } else if (line == "ponderhit") {
            m_searcher.ponderhit();
        } else if (line == "quit") {
            stop();
            m_quit = true;
        } else if (line == "perft") {
            auto start = std::chrono::high_resolution_clock::now();
            perft_divide(m_pos.last(), 7);
            auto end = std::chrono::high_resolution_clock::now();
            auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
            fmt::println(stdout, "{} ms", diff.count());
        }
    }

    int
    UCIEngine::loop(std::istream& in) {
        std::string line;
        while (!m_quit && std::getline(in, line)) {
            handle_command(line);
            std::fflush(stdout);
        }
        // commands piped in end before their search does: let it finish
        m_searcher.wait();
        return 0;
    }
} // namespace chepp
