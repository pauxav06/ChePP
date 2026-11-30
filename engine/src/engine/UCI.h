//
// Created by paul on 9/6/25.
//

#ifndef CHEPP_UCI_H
#define CHEPP_UCI_H
#include "core.h"
#include "search.h"
#include "tm.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace chepp {
    using UciCallbacT       = std::function<bool()>;
    inline auto uci_cb_none = []() { return true; };

    class EngineParameter {
      public:
        explicit EngineParameter(const std::string& name, UciCallbacT cb = uci_cb_none)
            : m_name(name), m_cb(std::move(cb)) {
        }
        virtual ~EngineParameter() = default;

        [[nodiscard]] const std::string&
        name() {
            return m_name;
        };
        [[nodiscard]] virtual std::string
        uci_declare() const = 0;
        virtual bool
        parse([[maybe_unused]] const std::string& value) {
            return m_cb();
        };
        [[nodiscard]] virtual std::string
        value_str() const = 0;

      protected:
        std::string m_name;
        UciCallbacT m_cb;
    };

    template <typename T>
    class ValueEngineParameter : public EngineParameter {
      public:
        explicit ValueEngineParameter(const std::string& name, T& underlying, T init, UciCallbacT cb = uci_cb_none)
            : EngineParameter(name, std::move(cb)), m_init(std::move(init)), m_value(underlying) {
            m_value = m_init;
        }

        ~ValueEngineParameter() override = default;

        [[nodiscard]] T
        value() const {
            return m_value;
        }

      protected:
        T  m_init{};
        T& m_value{};
    };

    class EngineParamCheck final : public ValueEngineParameter<bool> {
      public:
        explicit EngineParamCheck(const std::string& name,
                                  bool&              underlying,
                                  const bool         def = false,
                                  UciCallbacT        cb  = uci_cb_none)
            : ValueEngineParameter(name, underlying, def, std::move(cb)) {
        }

        [[nodiscard]] std::string
        uci_declare() const override {
            return fmt::format("option name {} type check default {}", m_name, m_init ? "true" : "false");
        }

        bool
        parse(const std::string& v) override {
            if (v == "true" || v == "1") {
                m_value = true;
                return EngineParameter::parse(v);
            }
            if (v == "false" || v == "0") {
                m_value = false;
                return EngineParameter::parse(v);
            }
            return false;
        }

        [[nodiscard]] std::string
        value_str() const override {
            return m_value ? "true" : "false";
        }
    };

    class EngineParamSpin final : public ValueEngineParameter<int> {
      public:
        EngineParamSpin(const std::string& name,
                        int&               underlying,
                        const int          init,
                        const int          min,
                        const int          max,
                        UciCallbacT        cb = uci_cb_none)
            : ValueEngineParameter(name, underlying, init, std::move(cb)), m_min(min), m_max(max) {
        }

        [[nodiscard]] std::string
        uci_declare() const override {
            return fmt::format("option name {} type spin default {} min {} max {}", m_name, m_init, m_min, m_max);
        }

        bool parse(const std::string& v) override {
            int val = 0;

            auto* begin = v.data();
            auto* end   = v.data() + v.size();

            if (auto [ptr, ec] = std::from_chars(begin, end, val); ec != std::errc() || ptr != end) {
                return false;
            }

            if (val < m_min || val > m_max) {
                return false;
            }

            m_value = val;
            return EngineParameter::parse(v);
        }

        [[nodiscard]] std::string
        value_str() const override {
            return std::to_string(m_value);
        }

      private:
        int m_min, m_max;
    };

    class EngineParamCombo final : public ValueEngineParameter<std::string> {
      public:
        EngineParamCombo(const std::string&       name,
                         std::string&             underlying,
                         std::string              def,
                         std::vector<std::string> choices,
                         UciCallbacT              cb = uci_cb_none)
            : ValueEngineParameter(name, underlying, std::move(def), std::move(cb)), m_choices(std::move(choices)) {
        }

        [[nodiscard]] std::string
        uci_declare() const override {
            std::string res{};
            fmt::format_to(std::back_inserter(res), "option name {} type combo default {}", m_name, m_init);
            for (const auto& c : m_choices) {
                fmt::format_to(std::back_inserter(res), " var {}", c);
            }

            return res;
        }

        bool
        parse(const std::string& v) override {
            if (std::ranges::find(m_choices, v) != m_choices.end()) {
                m_value = v;
                return EngineParameter::parse(v);
            }
            return false;
        }

        [[nodiscard]] std::string
        value_str() const override {
            return m_value;
        }

      private:
        std::vector<std::string> m_choices;
    };

    class EngineParamString final : public ValueEngineParameter<std::string> {
      public:
        explicit EngineParamString(const std::string& name,
                                   std::string&       underlying,
                                   std::string        init = "",
                                   UciCallbacT        cb   = uci_cb_none)
            : ValueEngineParameter(name, underlying, std::move(init), std::move(cb)) {
        }

        [[nodiscard]] std::string
        uci_declare() const override {
            return fmt::format("option name {} type string default {}", m_name, m_init);
        }

        bool
        parse(const std::string& v) override {
            m_value = v;
            return EngineParameter::parse(v);
        }

        [[nodiscard]] std::string
        value_str() const override {
            return m_value;
        }
    };

    class EngineParamButton final : public EngineParameter {
      public:
        explicit EngineParamButton(const std::string& name, UciCallbacT cb = uci_cb_none)
            : EngineParameter(name, std::move(cb)) {
        }

        [[nodiscard]] std::string
        uci_declare() const override {
            return fmt::format("option name {} type button", m_name);
        }

        bool
        parse(const std::string& v) override {
            return EngineParameter::parse(v);
        }

        [[nodiscard]] std::string
        value_str() const override {
            return "<button>";
        }
    };

    class EngineParameterHandler {
      public:
        template <typename T, typename... Args>
        T*
        add(Args&&... args) {
            auto param                  = std::make_unique<T>(std::forward<Args>(args)...);
            T*   ptr                    = param.get();
            m_params_map[param->name()] = ptr;
            m_params.push_back(std::move(param));
            return ptr;
        }

        void
        print_uci_options(FILE* os) const {
            for (const auto& p : m_params) {
                fmt::println(os, "{}", p->uci_declare());
            }
        }

        bool
        set(const std::string& name, const std::string& value) {
            auto it = m_params_map.find(name);
            if (it == m_params_map.end()) {
                return false;
            }
            return it->second->parse(value);
        }

        bool
        handle_setoption(const std::string& command) {
            std::istringstream iss(command);
            std::string        token;
            iss >> token;
            iss >> token;

            if (token != "name") {
                return false;
            }

            std::string name, value;
            std::string word;

            while (iss >> word) {
                if (word == "value") {
                    break;
                }
                if (!name.empty()) {
                    name += " ";
                }
                name += word;
            }

            std::getline(iss, value);
            if (!value.empty() && value[0] == ' ') {
                value.erase(0, 1);
            }

            if (name.empty()) {
                return false;
            }

            auto it = m_params_map.find(name);
            if (it == m_params_map.end()) {
                return false;
            }

            if (value.empty()) {
                value = "true";
            }
            return it->second->parse(value);
        }

      private:
        std::vector<std::unique_ptr<EngineParameter>>     m_params{};
        std::unordered_map<std::string, EngineParameter*> m_params_map{};
    };

    class UCIEngine {

        enum class State {
            Waiting,
            Searching,
            Pondering,
            Terminated,
        };
        using enum State;

        struct Parameters {
            int                      hash_size{};
            int                      threads{};
            std::string              tb_path{};
            bool                     ponder{false}; // GUIs send it; pondering itself is driven by go ponder
            TimeManager::Params      tm{};
            SearchThread::Parameters tunables;
        };

        Parameters             m_params{};
        std::atomic<State>     m_state{Waiting};
        Positions              m_pos{};
        SearchThreadHandler    m_thread_handler{};
        EngineParameterHandler m_param_handler{};
        TT                                   m_tt{}; // lifetime for the whole life of the engine
        std::unique_ptr<nnue::NetworkHandle> m_network;
        std::jthread m_worker; // destroy thread first calls join and waits before destroying TT

      public:
        struct Options {
            bool enable_tuning{false}; // expose search parameters as UCI options
        };

        // Allocates the transposition table and sets up the start position.
        [[nodiscard]] static Result<std::unique_ptr<UCIEngine>>
        create(std::unique_ptr<nnue::NetworkHandle> network, const Options options) {
            std::unique_ptr<UCIEngine> engine{new UCIEngine(std::move(network), options)};
            engine->m_tt.resize(static_cast<size_t>(engine->m_params.hash_size));
            if (auto ok = engine->m_pos.set_fen<true>(start_fen); !ok) {
                return tl::unexpected{std::move(ok.error())};
            }
            return engine;
        }

        UCIEngine(const UCIEngine&)            = delete;
        UCIEngine& operator=(const UCIEngine&) = delete;

      private:
        UCIEngine(std::unique_ptr<nnue::NetworkHandle> network, const Options options)
            : m_network(std::move(network)) {
            const bool enable_tuning = options.enable_tuning;
            m_param_handler.add<EngineParamSpin>("Hash", m_params.hash_size, 64, 1, 65536, [this] {
                m_tt.resize(static_cast<size_t>(m_params.hash_size));
                fmt::println(stdout, "info string Hash {}", m_params.hash_size);
                return true;
            });
            m_param_handler.add<EngineParamSpin>(
                "Threads", m_params.threads, 1, 1, std::thread::hardware_concurrency());
            m_param_handler.add<EngineParamSpin>("MultiPV", m_params.tunables.multipv, 1, 1, MAX_MOVES);
            m_param_handler.add<EngineParamCheck>("Ponder", m_params.ponder, false);
            m_param_handler.add<EngineParamSpin>("Move Overhead", m_params.tm.safety_margin, 50, 0, 5000);
            m_param_handler.add<EngineParamString>("SyzygyPath", m_params.tb_path, "", [this] {
                const bool init_ok = init_tb(m_params.tb_path);
                if (init_ok) {
                    fmt::println(stdout, "info string set tb path");
                } else {
                    fmt::println(stderr, "error: failed to set tb path");
                }
                return init_ok;
            });
            m_param_handler.add<EngineParamButton>("Clear Hash", [this] {
                m_tt.reset();
                fmt::println(stdout, "info string Hash cleared");
                return true;
            });
            m_param_handler.add<EngineParamButton>("Tune", [this] {
                return m_network->tune_sync();
            });
            m_param_handler.add<EngineParamButton>("Tune Async", [this] {
                return m_network->tune();
            });
            if (enable_tuning) {
                const auto add_spin = [this](const char* name, int& value, const int min, const int max) {
                    m_param_handler.add<EngineParamSpin>(name, value, value, min, max);
                };
                SearchThread::for_each_tunable(m_params.tunables, add_spin);
                add_spin("TmMovesToGo", m_params.tm.moves_to_go, 5, 60);
                add_spin("TmIncPct", m_params.tm.inc_pct, 0, 100);
                add_spin("TmHardMult", m_params.tm.hard_mult, 1, 10);
            }
        }

      public:

        void
        uci() const {
            fmt::println("id name ChePP");
            fmt::println("id author pauxav06");
            m_param_handler.print_uci_options(stdout);
            fmt::println("uciok");
        }

        void
        isready() const {
            fmt::println(stdout, "readyok");
        }

        void
        ucinewgame() {
            if (m_state != Waiting) {
                fmt::println(stdout, "info string ucinewgame failed: engine is not idle");
                return;
            }
            m_tt.reset();
            m_thread_handler.clear_histories();
            m_pos.clear();
            m_pos.set_fen(start_fen);
        }

        static Result<std::vector<Move>>
        parse_moves(std::istringstream& iss, Position& movegen) {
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
        position(const std::string& cmd) {
            if (m_state != Waiting) {
                return;
            }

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
                fmt::println(stderr, "error: {}", movegen.error());
                return;
            }
            if (iss >> token && token == "moves") {
                auto err = parse_moves(iss, *movegen);
                if (!err.has_value()) {
                    fmt::println(stderr, "error: {}", err.error());
                    return;
                }
                moves = *err;
            }

            Positions temp{};
            if (auto err = temp.set_fen<true>(fen, moves); !err) {
                fmt::println(stderr, "error: {}", err.error());
                return;
            }
            m_pos = temp;
        }

        void
        go(const std::string& cmd) {
            // a search that was told to stop may still be printing its bestmove
            if (m_worker.joinable()) m_worker.join();
            if (m_state != Waiting) return;

            TimeManager::UCIConstraints constraints;
            std::istringstream          iss(cmd);
            std::string                 token;

            while (iss >> token) {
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
                }
            }

            m_state = Searching;
            m_thread_handler.set(
                m_params.threads, m_params.tunables, m_params.tm, constraints, &m_tt, m_pos, *m_network);
            m_worker = std::jthread([&] {
                m_thread_handler.start([&] {
                    m_state = Waiting;
                });
            });

        }

        void
        eval() const {
            using namespace chepp::nnue;
            fmt::println(stdout, "{}", to_diagram(m_pos.last()));
            auto network = m_network->get();
            network->init(m_pos.last());
            fmt::println(stdout, "Evaluation for {} (cp):", uci::text(m_pos.last().side_to_move()));
            network->dbg_uci(m_pos.last().side_to_move());
        }

        void
        print_nnue() const {
            m_network->print();
        }

        // Searches fixed positions to a fixed depth on one thread; the node total is a signature of
        // the search that only changes when the search does.
        void
        bench(const int depth) {
            static constexpr std::array<std::string_view, 8> fens{
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
                "6k1/ppp2p2/2p5/4Pqbb/2P4p/1P2Q2P/P4BPK/4N3 w - - 0 33",
                "2r3k1/1pqnbp2/p1rp1np1/P2Np1Bp/4P2P/1N1R1PP1/1PPRQ1K1/8 b - - 23 39",
                "8/4Q3/2p5/2k2p2/p3p3/1bq3PP/rr4N1/5B1K b - - 17 57",
                "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            };
            if (m_state != Waiting) {
                return;
            }
            uint64_t nodes = 0;
            uint64_t time  = 0;
            for (const std::string_view fen : fens) {
                ucinewgame();
                if (!m_pos.set_fen<true>(std::string{fen})) {
                    fmt::println(stderr, "error: bad bench fen {}", fen);
                    return;
                }
                TimeManager::UCIConstraints constraints;
                constraints.depth = depth;
                m_thread_handler.set(1, m_params.tunables, m_params.tm, constraints, &m_tt, m_pos, *m_network);
                const auto [n, t] = m_thread_handler.start([] {});
                nodes += n;
                time += t;
            }
            ucinewgame();
            fmt::println(stdout, "{} nodes {} nps", nodes, nodes * 1000 / std::max<uint64_t>(time, 1));
            std::fflush(stdout);
        }

        void
        stop() {
            m_thread_handler.stop_all();
        }
        void
        handle_command(const std::string& line) {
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
                if (!m_param_handler.handle_setoption(line))
                    fmt::println(stderr, "error: unknown option or invalid value");
            } else if (line == "evaluate" || line == "eval") {
                eval();
            } else if (line == "bench" || line.rfind("bench ", 0) == 0) {
                const int depth = line.size() > 6 ? std::atoi(line.c_str() + 6) : 12;
                bench(depth > 0 ? depth : 12);
            } else if (line == "print") {
                fmt::println(stdout, "{}", to_diagram(m_pos.last()));
            } else if (line == "print-nnue") {
                print_nnue();
            } else if (line == "stop") {
                stop();
            } else if (line == "ponderhit") {
                m_thread_handler.ponderhit();
            } else if (line == "quit") {
                stop();
                m_state = Terminated;
            } else if (line == "perft") {
                auto start = std::chrono::high_resolution_clock::now();
                perft_divide(m_pos.last(), 7);
                auto end = std::chrono::high_resolution_clock::now();
                auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
                fmt::println(stdout, "{} ms", diff.count());
            }
        }

        int
        loop(std::istream& in) {
            std::string line;
            while (m_state != Terminated && std::getline(in, line)) {
                handle_command(line);
                std::fflush(stdout);
            }
            return 0;
        }
    };
} // namespace chepp

#endif // CHEPP_UCI_H
