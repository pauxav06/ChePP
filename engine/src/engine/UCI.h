//
// Created by paul on 9/6/25.
//

#ifndef CHEPP_UCI_H
#define CHEPP_UCI_H
#include "core.h"
#include "search.h"
#include "tm.h"

#include <optional>
#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace chepp {
    // runs after an option got a new value; an error rejects the value
    using UciCallbacT       = std::function<Result<void>()>;
    inline auto uci_cb_none = []() -> Result<void> { return {}; };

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
        virtual Result<void>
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
        // sets the value and runs the callback; a rejected value is undone
        Result<void>
        assign(T value) {
            T previous = std::exchange(m_value, std::move(value));
            if (auto ok = EngineParameter::parse({}); !ok) {
                m_value = std::move(previous);
                return ok;
            }
            return {};
        }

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

        Result<void>
        parse(const std::string& v) override {
            if (v == "true" || v == "1") return assign(true);
            if (v == "false" || v == "0") return assign(false);
            return fail(Errc::InvalidOptionValue, fmt::format("{}: expected true or false, got {}", m_name, v));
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

        Result<void>
        parse(const std::string& v) override {
            int val = 0;
            if (auto [ptr, ec] = std::from_chars(v.data(), v.data() + v.size(), val);
                ec != std::errc() || ptr != v.data() + v.size() || val < m_min || val > m_max) {
                return fail(Errc::InvalidOptionValue,
                            fmt::format("{}: expected an integer in {}..{}, got {}", m_name, m_min, m_max, v));
            }
            return assign(val);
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

        Result<void>
        parse(const std::string& v) override {
            if (std::ranges::find(m_choices, v) == m_choices.end()) {
                return fail(Errc::InvalidOptionValue, fmt::format("{}: {} is not one of its choices", m_name, v));
            }
            return assign(v);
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

        // UCI writes the empty string as <empty>
        [[nodiscard]] std::string
        uci_declare() const override {
            return fmt::format("option name {} type string default {}", m_name, m_init.empty() ? "<empty>" : m_init);
        }

        Result<void>
        parse(const std::string& v) override {
            return assign(v == "<empty>" ? std::string{} : v);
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

        Result<void>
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
            m_params_map[lower(param->name())] = ptr;
            m_params.push_back(std::move(param));
            return ptr;
        }

        void
        print_uci_options(FILE* os) const {
            for (const auto& p : m_params) {
                fmt::println(os, "{}", p->uci_declare());
            }
        }

        // setoption name <name> [value <value>]; names are case-insensitive
        Result<void>
        handle_setoption(const std::string& command) {
            std::istringstream iss(command);
            std::string        token;
            iss >> token >> token;
            if (token != "name") {
                return fail(Errc::UnknownOption, "expected: setoption name <name> [value <value>]");
            }

            std::string name, word;
            while (iss >> word && word != "value") {
                if (!name.empty()) name += ' ';
                name += word;
            }
            std::string value;
            std::getline(iss, value);
            if (!value.empty() && value.front() == ' ') value.erase(0, 1);

            const auto it = m_params_map.find(lower(name));
            if (it == m_params_map.end()) {
                return fail(Errc::UnknownOption, name);
            }
            return it->second->parse(value);
        }

      private:
        [[nodiscard]] static std::string
        lower(std::string s) {
            std::ranges::transform(s, s.begin(), [](const unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return s;
        }

        std::vector<std::unique_ptr<EngineParameter>>     m_params{};
        std::unordered_map<std::string, EngineParameter*> m_params_map{};
    };

    class UCIEngine {
        struct Parameters {
            int                      hash_size{};
            int                      threads{};
            std::string              tb_path{};
            bool                     ponder{false}; // GUIs send it; pondering itself is driven by go ponder
            bool                     auto_tune{false}; // tunes the kernels when set to true
            TimeManager::Params      tm{};
            SearchThread::Parameters tunables;
        };

        Parameters                           m_params{};
        Positions                            m_pos{};
        EngineParameterHandler               m_param_handler{};
        TT                                   m_tt{};
        std::unique_ptr<nnue::NetworkHandle> m_network;
        Searcher                             m_searcher; // uses m_tt and m_network, destroyed before them
        bool                                 m_quit{false};

      public:
        struct Options {
            bool enable_tuning{false}; // expose search parameters as UCI options
        };

        // Allocates the transposition table and sets up the start position.
        [[nodiscard]] static Result<std::unique_ptr<UCIEngine>>
        create(std::unique_ptr<nnue::NetworkHandle> network, const Options options);

        UCIEngine(const UCIEngine&)            = delete;
        UCIEngine& operator=(const UCIEngine&) = delete;

      private:
        UCIEngine(std::unique_ptr<nnue::NetworkHandle> network, const Options options);

      public:

        void
        uci() const;

        void
        isready() const;

        void
        ucinewgame();

        static Result<std::vector<Move>>
        parse_moves(std::istringstream& iss, Position& movegen);

        void
        position(const std::string& cmd);

        void
        go(const std::string& cmd);

        void
        eval() const;

        void
        print_nnue() const;

        // Fixed positions and depth on one thread; the node total is the search signature.
        void
        bench(const int depth);

        // Searches the bench positions; the node total, or nothing on a bad position.
        std::optional<uint64_t>
        search_bench(int depth);

        // Layer inputs recorded during a short bench search.
        nnue::LayerSamples
        capture_samples();

        void
        stop();
        void
        handle_command(const std::string& line);

        int
        loop(std::istream& in);
    };
} // namespace chepp

#endif // CHEPP_UCI_H
