#include "core.h"

#include <gtest/gtest.h>
#include <random>
#include <unordered_map>

namespace chepp {

    template <typename E>
    void
    expect_notation_roundtrip(const EnumRange<E> range) {
        for (const E e : range) {
            const std::string s    = uci::to_string(e);
            const auto        back = uci::parse<E>(s);
            ASSERT_TRUE(back.has_value()) << "cannot parse " << s;
            EXPECT_EQ(*back, e) << s;
        }
    }

    TEST(UciNotation, EnumRoundtrip) {
        expect_notation_roundtrip(FILES);
        expect_notation_roundtrip(RANKS);
        expect_notation_roundtrip(SQUARES);
        expect_notation_roundtrip(PIECE_TYPES);
        expect_notation_roundtrip(COLORS);
        expect_notation_roundtrip(PIECES);
    }

    std::string
    random_string(std::mt19937& gen, const size_t length) {
        static constexpr std::string_view chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-";
        std::uniform_int_distribution<size_t> dis(0, chars.size() - 1);
        std::string                           result;
        for (size_t i = 0; i < length; ++i) {
            result += chars[dis(gen)];
        }
        return result;
    }

    template <typename E>
    void
    expect_parse_injective(const Usize max_valid) {
        std::mt19937                         gen{42};
        std::uniform_int_distribution<Usize> len(0, 3);
        std::unordered_map<std::string, E>   parsed;
        for (int i = 0; i < 10000; ++i) {
            const std::string s = random_string(gen, len(gen));
            if (const auto e = uci::parse<E>(s)) {
                EXPECT_EQ(uci::to_string(*e), s);
                parsed.insert_or_assign(s, *e);
            }
        }
        EXPECT_LE(parsed.size(), max_valid);
    }

    TEST(UciNotation, ParseIsInjective) {
        expect_parse_injective<File>(N_FILES + 1);
        expect_parse_injective<Rank>(N_RANKS + 1);
        expect_parse_injective<Square>(N_SQUARES + 1);
        expect_parse_injective<PieceType>(N_PIECE_TYPES + 1);
        expect_parse_injective<Color>(N_COLORS + 1);
        expect_parse_injective<Piece>(N_PIECES + 1);
    }

    TEST(Square, FileRankConversions) {
        for (const File f : FILES) {
            for (const Rank r : RANKS) {
                const Square sq = make_square(f, r);
                EXPECT_EQ(file_of(sq), f);
                EXPECT_EQ(rank_of(sq), r);
                EXPECT_EQ(uci::to_string(sq), uci::to_string(f) + uci::to_string(r));
                EXPECT_EQ(rank_of(flip_file(sq)), r);
                EXPECT_EQ(idx(file_of(flip_file(sq))) + idx(f), idx(FILE_H));
                EXPECT_EQ(file_of(flip_rank(sq)), f);
                EXPECT_EQ(idx(rank_of(flip_rank(sq))) + idx(r), idx(RANK_8));
            }
        }
    }

    TEST(Square, Increment) {
        Square sq = A1;
        ++sq;
        EXPECT_EQ(sq, B1);
        --sq;
        EXPECT_EQ(sq, A1);
        EXPECT_EQ(A1 + NORTH, A2);
        EXPECT_EQ(H8 - NORTH_EAST, G7);
    }

    TEST(Piece, MakeAndSplit) {
        for (const Piece pc : PIECES) {
            EXPECT_EQ(make_piece(color_of(pc), type_of(pc)), pc);
        }
        EXPECT_EQ(type_of(NO_PIECE), NO_PIECE_TYPE);
        EXPECT_EQ(piece_value(B_ROOK), piece_value(ROOK));
    }

    TEST(Color, Opposite) {
        EXPECT_EQ(~WHITE, BLACK);
        EXPECT_EQ(~(~BLACK), BLACK);
    }

    TEST(Castling, KingAndRookMoves) {
        const auto [kfrom, kto] = king_move(WHITE_KINGSIDE);
        const auto [rfrom, rto] = rook_move(WHITE_KINGSIDE);
        EXPECT_EQ(kfrom, E1);
        EXPECT_EQ(kto, G1);
        EXPECT_EQ(rfrom, H1);
        EXPECT_EQ(rto, F1);
        for (const CastlingType ct : CASTLING_TYPES) {
            EXPECT_EQ(make_castling_type(color_of(ct), side_of(ct)), ct);
        }
    }

    TEST(BitHelpersTest, PopcountAndLSBMSB) {
        using u64 = uint64_t;
        u64 x     = (u64(1) << 0) | (u64(1) << 3) | (u64(1) << 63);
        EXPECT_EQ(bit::popcount(x), 3);
        EXPECT_EQ(bit::get_lsb(x), 0);
        EXPECT_EQ(bit::get_msb(x), 63);

        u64 y   = x;
        int lsb = bit::pop_lsb(y);
        EXPECT_EQ(lsb, 0);
        EXPECT_EQ(bit::get_lsb(y), 3);

        u64 z   = x;
        int msb = bit::pop_msb(z);
        EXPECT_EQ(msb, 63);
    }

    TEST(MoveTest, BasicEncodeDecode) {
        const Move m{E2, E4};
        EXPECT_EQ(m.from_sq(), E2);
        EXPECT_EQ(m.to_sq(), E4);
        EXPECT_EQ(uci::to_string(m), "e2e4");
        EXPECT_EQ(m.type_of(), NORMAL);
    }

    TEST(MoveTest, PromotionAndPromotionType) {
        const Move pm = Move::make<PROMOTION>(E7, E8, QUEEN);
        EXPECT_EQ(pm.type_of(), PROMOTION);
        EXPECT_EQ(pm.promotion_type(), QUEEN);
        EXPECT_EQ(uci::to_string(pm), "e7e8q");
        const Move pm1 = Move::make<PROMOTION>(F2, F1, KNIGHT);
        EXPECT_EQ(pm1.type_of(), PROMOTION);
        EXPECT_EQ(pm1.promotion_type(), KNIGHT);
        EXPECT_EQ(uci::to_string(pm1), "f2f1n");
    }

    TEST(MoveTest, CastlingEncoding) {
        const Move cm = Move::make<CASTLING>(E1, G1, WHITE_KINGSIDE);
        EXPECT_EQ(cm.type_of(), CASTLING);
        EXPECT_EQ(cm.castling_type(), WHITE_KINGSIDE);
        EXPECT_EQ(uci::to_string(cm), "e1g1");
    }

    TEST(MoveFromUciTest, NormalPawnMove) {
        auto pieces    = filled<Piece, N_SQUARES>(NO_PIECE);
        pieces[idx(E2)] = W_PAWN;
        const auto mv  = uci::parse<Move>("e2e4", uci::MoveContext{pieces, NO_SQUARE, CastlingRights::none()});
        ASSERT_TRUE(mv.has_value());
        EXPECT_EQ(mv->from_sq(), E2);
        EXPECT_EQ(mv->to_sq(), E4);
        EXPECT_EQ(mv->type_of(), NORMAL);
    }

    TEST(MoveFromUciTest, EnPassant) {
        auto pieces    = filled<Piece, N_SQUARES>(NO_PIECE);
        pieces[idx(E5)] = W_PAWN;
        const auto mv  = uci::parse<Move>("e5d6", uci::MoveContext{pieces, D6, CastlingRights::none()});
        ASSERT_TRUE(mv.has_value());
        EXPECT_EQ(mv->type_of(), EN_PASSANT);

        const auto mv1 = uci::parse<Move>("e5d6", uci::MoveContext{pieces, NO_SQUARE, CastlingRights::none()});
        ASSERT_TRUE(mv1.has_value());
        EXPECT_EQ(mv1->type_of(), NORMAL);
    }

    TEST(MoveFromUciTest, Castling) {
        auto pieces    = filled<Piece, N_SQUARES>(NO_PIECE);
        pieces[idx(E1)] = W_KING;
        pieces[idx(H1)] = W_ROOK;
        CastlingRights cr{WHITE_KINGSIDE};
        const auto     mv = uci::parse<Move>("e1g1", uci::MoveContext{pieces, NO_SQUARE, cr});
        ASSERT_TRUE(mv.has_value());
        EXPECT_EQ(mv->type_of(), CASTLING);
        EXPECT_EQ(mv->castling_type(), WHITE_KINGSIDE);

        cr.remove(CastlingRights::all());

        const auto mv1 = uci::parse<Move>("e1g1", uci::MoveContext{pieces, NO_SQUARE, cr});
        ASSERT_TRUE(mv1.has_value());
        EXPECT_EQ(mv1->type_of(), NORMAL);
    }

    TEST(MoveFromUciTest, Invalid) {
        const auto pieces = filled<Piece, N_SQUARES>(NO_PIECE);
        for (const auto* s : {"", "e2", "e2e9", "i2e4", "e7e8x", "e2e4qq"}) {
            const auto res = uci::parse<Move>(s, uci::MoveContext{pieces, NO_SQUARE, CastlingRights::none()});
            ASSERT_FALSE(res.has_value()) << s;
            EXPECT_EQ(res.error().code, Errc::InvalidMove) << s;
        }
    }

    TEST(FenTest, Roundtrip) {
        for (const auto* s : {start_fen,
                              "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                              "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
                              "8/8/8/4k3/8/8/3QK3/8 w - - 12 40"}) {
            const auto fen = uci::parse<Fen>(s);
            ASSERT_TRUE(fen.has_value()) << s << ": " << fmt::to_string(fen.error());
            EXPECT_EQ(uci::to_string(*fen), s);
        }
    }

    TEST(FenTest, Invalid) {
        for (const auto* s : {"",
                              "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0",
                              "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1",
                              "rnbqkbnr/ppppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                              "rnbqkbnr/pppppppp/9/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                              "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
                              "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkx - 0 1",
                              "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e9 0 1",
                              "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 0",
                              "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - x 1"}) {
            const auto res = uci::parse<Fen>(s);
            ASSERT_FALSE(res.has_value()) << s;
            EXPECT_EQ(res.error().code, Errc::InvalidFen) << s;
        }
    }

    TEST(FenTest, ErrorNamesTheBadField) {
        const auto res = uci::parse<Fen>("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkx - 0 1");
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, Errc::InvalidFen);
        EXPECT_EQ(fmt::to_string(res.error()), "invalid fen: invalid castling rights: 'KQkx'");
    }

    TEST(PositionsTest, SetFenRejectsIllegalMove) {
        Positions         positions{};
        std::vector<Move> moves{Move::make<NORMAL>(E2, E4), Move::make<NORMAL>(E2, E5)};
        const auto        res = positions.set_fen<true>(start_fen, moves);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code, Errc::IllegalMove);
        EXPECT_EQ(fmt::to_string(res.error()), "illegal move: moves[1] = e2e5");
    }

    TEST(CastlingRights, RoundtripAndInvalid) {
        EXPECT_EQ(uci::to_string(CASTLING_NONE), "-");
        EXPECT_EQ(uci::to_string(CASTLING_K), "K");
        EXPECT_EQ(uci::to_string(CASTLING_Q), "Q");
        EXPECT_EQ(uci::to_string(CASTLING_KQ), "KQ");
        EXPECT_EQ(uci::to_string(CASTLING_kq), "kq");
        EXPECT_EQ(uci::to_string(CASTLING_KQkq), "KQkq");

        auto opt = uci::parse<CastlingRights>("KQ");
        ASSERT_TRUE(opt.has_value());
        EXPECT_EQ(opt->mask(), CASTLING_KQ.mask());

        auto opt2 = uci::parse<CastlingRights>("KQkq");
        ASSERT_TRUE(opt2.has_value());
        EXPECT_EQ(opt2->mask(), CASTLING_KQkq.mask());

        const auto bad = uci::parse<CastlingRights>("invalid");
        ASSERT_FALSE(bad.has_value());
        EXPECT_EQ(bad.error().code, Errc::InvalidCastlingRights);
        EXPECT_EQ(fmt::to_string(bad.error()), "invalid castling rights: 'invalid'");
    }

    TEST(CastlingRights, AddThenRemove) {
        CastlingRights cr = CastlingRights::none();
        EXPECT_TRUE(cr.empty());

        cr.add(WHITE_KINGSIDE);
        EXPECT_TRUE(cr.has(WHITE_KINGSIDE));
        EXPECT_FALSE(cr.has(WHITE_QUEENSIDE));
        EXPECT_EQ(uci::to_string(cr), "K");

        cr.add(WHITE_QUEENSIDE);
        EXPECT_TRUE(cr.has(WHITE_QUEENSIDE));
        EXPECT_EQ(uci::to_string(cr), "KQ");

        cr.remove(WHITE_KINGSIDE);
        EXPECT_FALSE(cr.has(WHITE_KINGSIDE));
        EXPECT_TRUE(cr.has(WHITE_QUEENSIDE));
        EXPECT_EQ(uci::to_string(cr), "Q");
    }

    TEST(CastlingRights, RemoveOtherAndKeep) {
        CastlingRights all = CastlingRights::all();
        EXPECT_EQ(all.mask(), CASTLING_KQkq.mask());

        all.remove(CASTLING_KQ);
        EXPECT_EQ(all.mask(), CASTLING_kq.mask());
        EXPECT_FALSE(all.has_any_color(WHITE));
        EXPECT_TRUE(all.has_any_color(BLACK));

        CastlingRights fresh = CastlingRights::all();
        fresh.keep(CASTLING_K);
        EXPECT_EQ(fresh.mask(), CASTLING_K.mask());
        EXPECT_TRUE(fresh.has(WHITE_KINGSIDE));
        EXPECT_FALSE(fresh.has(WHITE_QUEENSIDE));
        EXPECT_FALSE(fresh.has(BLACK_KINGSIDE));
    }

    TEST(CastlingRights, IntConstructorBounds) {
        const CastlingRights big(static_cast<int>(0xFFFF));
        EXPECT_EQ(big.mask(), CASTLING_KQkq.mask());

        const CastlingRights small(3);
        EXPECT_EQ(small.mask(), CASTLING_KQ.mask());
    }

    TEST(CastlingRights, Queries) {
        const CastlingRights cr{WHITE_KINGSIDE, BLACK_QUEENSIDE};
        EXPECT_TRUE(cr.has_any());
        EXPECT_TRUE(cr.has(WHITE_KINGSIDE));
        EXPECT_TRUE(cr.has(BLACK_QUEENSIDE));
        EXPECT_FALSE(cr.has(WHITE_QUEENSIDE));
        EXPECT_TRUE(cr.has_any_color(WHITE));
        EXPECT_TRUE(cr.has_any_color(BLACK));
    }

    TEST(CastlingRights, KingAndRookMovesRemoveCorrectRights) {
        const CastlingRights full = CastlingRights::all();
        EXPECT_EQ(full.mask(), CASTLING_KQkq.mask());

        const Move           mk   = Move::make<NORMAL>(E1, G1);
        const CastlingRights lost = full.lost_from_move(mk);
        EXPECT_EQ(lost.mask(), CASTLING_KQ.mask());

        const CastlingRights lost2 = CASTLING_K.lost_from_move(mk);
        EXPECT_EQ(lost2.mask(), CASTLING_K.mask());

        const CastlingRights lost3 = CASTLING_KQkq.lost_from_move(Move::make<NORMAL>(H1, F1));
        EXPECT_EQ(lost3.mask(), CASTLING_K.mask());

        const CastlingRights lost4 = CASTLING_KQkq.lost_from_move(Move::make<NORMAL>(A8, B8));
        EXPECT_EQ(lost4.mask(), CASTLING_q.mask());
    }
} // namespace chepp
