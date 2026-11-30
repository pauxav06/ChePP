#include <engine.h>
#include <gtest/gtest.h>

#include <sstream>

namespace chepp {
    namespace {
        // Runs the commands through a fresh engine and returns everything it printed.
        std::string
        run(const std::string& commands) {
            auto network = nnue::NetworkHandle::load_embedded();
            EXPECT_TRUE(network.has_value());
            auto engine = UCIEngine::create(std::move(*network), UCIEngine::Options{});
            EXPECT_TRUE(engine.has_value());

            std::istringstream in{commands};
            testing::internal::CaptureStdout();
            (*engine)->loop(in);
            std::fflush(stdout);
            return testing::internal::GetCapturedStdout();
        }

        std::vector<std::string>
        lines_starting(const std::string& out, const std::string& prefix) {
            std::vector<std::string> res;
            std::istringstream       in{out};
            for (std::string line; std::getline(in, line);) {
                if (line.rfind(prefix, 0) == 0) res.push_back(line);
            }
            return res;
        }

        std::string
        bestmove(const std::string& out) {
            const auto lines = lines_starting(out, "bestmove ");
            EXPECT_EQ(lines.size(), 1u) << out;
            if (lines.empty()) return {};
            std::istringstream in{lines.front()};
            std::string        word, move;
            in >> word >> move;
            return move;
        }
    } // namespace

    TEST(Uci, Handshake) {
        const auto out = run("uci\nisready\n");
        EXPECT_EQ(lines_starting(out, "id name ").size(), 1u);
        EXPECT_FALSE(lines_starting(out, "option name Hash type spin").empty());
        EXPECT_FALSE(lines_starting(out, "option name SyzygyPath type string default <empty>").empty());
        EXPECT_EQ(lines_starting(out, "uciok").size(), 1u);
        EXPECT_EQ(lines_starting(out, "readyok").size(), 1u);
    }

    TEST(Uci, GoDepthPlaysALegalMove) {
        const auto out = run("position startpos moves e2e4 e7e5\ngo depth 6\n");
        const auto move = bestmove(out);
        EXPECT_EQ(move.size(), 4u);
        EXPECT_FALSE(lines_starting(out, "info depth 6 seldepth").empty());
    }

    TEST(Uci, GoNodesStops) {
        EXPECT_FALSE(bestmove(run("position startpos\ngo nodes 20000\n")).empty());
    }

    TEST(Uci, GoMateFindsTheMate) {
        const auto out =
            run("position fen r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4\ngo mate 1\n");
        EXPECT_EQ(bestmove(out), "h5f7");
        EXPECT_NE(out.find("score mate 1 "), std::string::npos);
    }

    TEST(Uci, SearchmovesRestrictsTheRoot) {
        EXPECT_EQ(bestmove(run("position startpos\ngo searchmoves a2a3 depth 6\n")), "a2a3");
    }

    TEST(Uci, InfiniteWaitsForStop) {
        const auto out = run("position startpos\ngo infinite\nisready\nstop\n");
        EXPECT_FALSE(bestmove(out).empty());
        EXPECT_EQ(lines_starting(out, "readyok").size(), 1u);
    }

    TEST(Uci, PonderhitAndStopEndPondering) {
        EXPECT_FALSE(bestmove(run("position startpos\ngo ponder wtime 1000 btime 1000\nponderhit\n")).empty());
        EXPECT_FALSE(bestmove(run("position startpos\ngo ponder wtime 1000 btime 1000\nstop\n")).empty());
    }

    TEST(Uci, MultiPvPrintsEachLine) {
        const auto out = run("setoption name MultiPV value 3\nposition startpos\ngo depth 5\n");
        for (const char* k : {"multipv 1 ", "multipv 2 ", "multipv 3 "}) {
            EXPECT_NE(out.find(k), std::string::npos) << k;
        }
    }

    TEST(Uci, OptionErrorsAreReported) {
        const auto out = run("setoption name hash value 16\n"           // case-insensitive, accepted silently
                             "setoption name Hash value 0\n"            // out of range
                             "setoption name Ponder value maybe\n"      // not a bool
                             "setoption name Bogus value 1\n");         // unknown
        const auto errors = lines_starting(out, "info string error: ");
        ASSERT_EQ(errors.size(), 3u) << out;
        EXPECT_NE(errors[0].find("Hash"), std::string::npos);
        EXPECT_NE(errors[1].find("Ponder"), std::string::npos);
        EXPECT_NE(errors[2].find("unknown option: Bogus"), std::string::npos);
    }

    TEST(Uci, IllegalPositionKeepsThePreviousOne) {
        const auto out = run("position startpos moves e2e4\nposition startpos moves e2e5\ngo searchmoves e7e5 depth 3\n");
        EXPECT_FALSE(lines_starting(out, "info string error: illegal move").empty());
        // e7e5 is only legal if the first position (after e2e4) was kept
        EXPECT_EQ(bestmove(out), "e7e5");
    }

    TEST(Uci, OnlyMoveIsPlayedWithoutSearching) {
        const auto out = run("position fen 7k/8/8/8/8/8/1q6/K7 w - - 0 1\ngo wtime 60000 btime 60000\n");
        EXPECT_EQ(bestmove(out), "a1b2");
        EXPECT_TRUE(lines_starting(out, "info depth 1 ").empty()) << out;
    }

    TEST(Uci, OnlyMoveWhilePonderingAnswersAtPonderhit) {
        const auto out = run("position fen 3Qk2r/p3qppp/2p1bn2/2n5/P6N/1pB3PP/1P3P2/2KR1B1R b k - 0 1\n"
                             "go ponder wtime 60000 btime 60000\nponderhit\n");
        EXPECT_EQ(bestmove(out), "e7d8");
        EXPECT_TRUE(lines_starting(out, "info depth 1 ").empty()) << out;
    }

    TEST(Uci, BenchIsDeterministic) {
        // the last line is "<nodes> nodes <nps> nps"
        const auto nodes = [](const std::string& out) {
            const auto line = out.substr(out.rfind('\n', out.size() - 2) + 1);
            return line.substr(0, line.find(' '));
        };
        const auto first = nodes(run("bench 6\n"));
        EXPECT_FALSE(first.empty());
        EXPECT_EQ(first, nodes(run("bench 6\n")));
    }
} // namespace chepp
