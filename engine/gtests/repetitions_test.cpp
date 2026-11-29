//
// Created by paul on 7/30/25.
//

#include "core.h"
#include <gtest/gtest.h>

namespace chepp {
    // Moves played after set_fen are inside the search tree: a position repeating one reached
    // after the root is a draw on its second occurrence. Repeating the root itself is not.
    TEST(Repetitions, NullMovesRepeatInsideTheTree) {
        Positions positions{};
        positions.set_fen(start_fen);
        positions.do_move(Move::null());
        ASSERT_FALSE(positions.is_repetition());
        positions.do_move(Move::null()); // root position again
        ASSERT_FALSE(positions.is_repetition());
        positions.do_move(Move::null()); // repeats the position after the first null move
        ASSERT_TRUE(positions.is_repetition());
    }

    TEST(Repetitions, KnightShuffleRepeatsInsideTheTree) {
        Positions positions{};
        positions.set_fen(start_fen);
        for (const Move m : {Move::make<NORMAL>(G1, F3), Move::make<NORMAL>(G8, F6), Move::make<NORMAL>(F3, G1),
                             Move::make<NORMAL>(F6, G8)}) {
            positions.do_move(m);
            ASSERT_FALSE(positions.is_repetition()) << uci::to_string(m);
        }
        positions.do_move(Move::make<NORMAL>(G1, F3)); // seen after the root
        ASSERT_TRUE(positions.is_repetition());
    }

    // Before the root (game history) a position must occur three times.
    TEST(Repetitions, GameHistoryNeedsThreefold) {
        const std::vector<Move> shuffle{Move::make<NORMAL>(G1, F3),
                                        Move::make<NORMAL>(G8, F6),
                                        Move::make<NORMAL>(F3, G1),
                                        Move::make<NORMAL>(F6, G8)};

        Positions once{};
        ASSERT_TRUE(once.set_fen<true>(start_fen, shuffle).has_value());
        EXPECT_FALSE(once.is_repetition()); // start position twice
        once.do_move(Move::make<NORMAL>(G1, F3));
        EXPECT_FALSE(once.is_repetition()); // twice, the first one before the root

        std::vector<Move> twice = shuffle;
        twice.insert(twice.end(), shuffle.begin(), shuffle.end());
        Positions three{};
        ASSERT_TRUE(three.set_fen<true>(start_fen, twice).has_value());
        EXPECT_TRUE(three.is_repetition()); // start position three times
    }

    TEST(FiftyMoveRule, FiftyRookShuffleIsDraw) {
        Positions positions{};
        positions.set_fen("K1k5/pppppppp/8/8/8/8/8/R7 w - - 0 1");

        Square sq_from = A1;
        for (Square sq_to = B1; sq_to <= B4; ++sq_to) {
            const Move mv = Move::make<NORMAL>(sq_from, sq_to);
            positions.do_move(mv);
            positions.do_move(Move::null());
            positions.do_move(Move::null());
            positions.do_move(Move::null());

            sq_from = sq_to;

            ASSERT_EQ(positions.is_50_move_rule(), sq_to == B4)
                << "halfmoves clock: " << positions.last().halfmove_clock();
        }
    }

    TEST(FiftyMoveRule, PawnMoveResetsFiftyRookShuffleIsDraw) {
        Positions positions{};
        positions.set_fen("K1k5/pppppppp/8/8/8/8/8/R7 w - - 0 1");

        Square sq_from = A1;
        for (Square sq_to = B1; sq_to < C4; ++sq_to) {
            const Move mv = Move::make<NORMAL>(sq_from, sq_to);
            if (sq_from == C2) {
                positions.do_move(Move::null());
                positions.do_move(Move::make<NORMAL>(H7, H6));
            }
            positions.do_move(mv);
            positions.do_move(Move::null());
            positions.do_move(Move::null());
            positions.do_move(Move::null());

            sq_from = sq_to;

            ASSERT_EQ(positions.is_50_move_rule(), false) << "halfmoves clock: " << positions.last().halfmove_clock();
        }
    }
} // namespace chepp