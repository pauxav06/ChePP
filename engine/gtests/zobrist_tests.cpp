//
// Created by paul on 7/30/25.
//

#include <core.h>
#include <gtest/gtest.h>

// These tests are now not necessary, as the position.is_ok() function
// performs much more thorough testing of state including zobrist. it is called by the perft test.

namespace chepp {
    TEST(ZobristTranspositions, EnPassantRightsAffectHash) {
        // capturable by the d4 pawn: part of the hash
        Position pos1 = *Position::from_fen(*uci::parse<Fen>("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"));
        Position pos2 = *Position::from_fen(*uci::parse<Fen>("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"));
        EXPECT_NE(pos1.hash(), pos2.hash());

        // no pawn can capture: dropped, same position as without it
        pos1 = *Position::from_fen(*uci::parse<Fen>("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"));
        pos2 = *Position::from_fen(*uci::parse<Fen>("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"));
        EXPECT_EQ(pos1.ep_square(), NO_SQUARE);
        EXPECT_EQ(pos1.hash(), pos2.hash());

        pos1 = *Position::from_fen(*uci::parse<Fen>("k1K5/3p4/8/4P3/8/8/8/8 b - - 0 1"));
        pos2 = *Position::from_fen(*uci::parse<Fen>("k1K5/8/8/3pP3/8/8/8/8 w - - 0 1"));

        pos1.do_move(Move::make<NORMAL>(D7, D5));

        EXPECT_NE(pos1.hash(), pos2.hash());

        pos1.do_move(Move::make<EN_PASSANT>(E5, D6));
        pos2.do_move(Move::make<EN_PASSANT>(E5, D6));

        EXPECT_EQ(pos1.hash(), pos2.hash());
    }

    TEST(ZobristTranspositions, CastlingRightsAffectHash) {
        Position pos1 = *Position::from_fen(*uci::parse<Fen>("rnbqkbnr/8/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"));
        Position pos2 = *Position::from_fen(*uci::parse<Fen>("rnbqkbnr/8/8/8/8/8/PPPPPPPP/RNBQKBNR b KQ - 0 1"));

        EXPECT_NE(pos1.hash(), pos2.hash());

        pos1.do_move(Move::make<NORMAL>(E8, E7));
        pos1.do_move(Move::null());
        pos1.do_move(Move::make<NORMAL>(E7, E8));
        pos1.do_move(Move::null());

        EXPECT_EQ(pos1.hash(), pos2.hash());
    }
    TEST(ZobristTranspositions, DoublePushWithoutCapturerSetsNoEpSquare) {
        Position pos = *Position::from_fen(*uci::parse<Fen>(start_fen));
        pos.do_move(Move::make<NORMAL>(E2, E4));
        EXPECT_EQ(pos.ep_square(), NO_SQUARE);

        // a knight next to the pushed pawn must not create an ep square
        Position pos2 = *Position::from_fen(*uci::parse<Fen>("4k3/8/8/8/5n2/8/4P3/4K3 w - - 0 1"));
        pos2.do_move(Move::make<NORMAL>(E2, E4));
        EXPECT_EQ(pos2.ep_square(), NO_SQUARE);
    }

    TEST(PositionValidation, RejectsUnsearchablePositions) {
        for (const auto* fen : {"8/8/8/8/8/8/8/8 w - - 0 1",
                                "4k3/8/8/8/8/8/8/3KK3 w - - 0 1",
                                "4k3/8/8/8/8/8/8/P3K3 w - - 0 1",
                                "4k3/8/8/8/8/8/8/4K3 w K - 0 1",
                                "4k3/8/8/8/8/8/8/4R1K1 w - - 0 1",
                                "4k3/8/8/8/8/8/8/4K3 w - e6 0 1"}) {
            const auto fen_ok = uci::parse<Fen>(fen);
            ASSERT_TRUE(fen_ok.has_value()) << fen;
            const auto pos = Position::from_fen(*fen_ok);
            ASSERT_FALSE(pos.has_value()) << fen;
            EXPECT_EQ(pos.error().code, Errc::InvalidPosition) << fen;
        }
    }

    TEST(PositionValidation, RejectsIllegalUciMoves) {
        Positions positions{};
        // b5 bishop does not pin the d2 pawn: legal
        std::vector<Move> moves{Move::make<NORMAL>(D2, D3)};
        ASSERT_TRUE(positions.set_fen<true>("4k3/8/8/1b6/8/8/3P4/4K3 w - - 0 1", moves).has_value());
        // b4 bishop pins the d2 pawn to the e1 king: pseudo-legal but illegal
        std::vector<Move> pinned{Move::make<NORMAL>(D2, D4)};
        const auto        res = positions.set_fen<true>("4k3/8/8/8/1b6/8/3P4/4K3 w - - 0 1", pinned);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, Errc::IllegalMove);
    }
} // namespace chepp
