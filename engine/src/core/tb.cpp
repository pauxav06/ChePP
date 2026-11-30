#include "format.h"
#include "movegen.h"
#include "position.h"

#include <filesystem>

#if CHEPP_USE_TB
#include "tbconfig.h"
#include "tbprobe.c"
// fathom macros that would clash with our code below
#undef popcount
#endif

namespace chepp {
    Result<void>
    init_tb(const std::string_view path) {
#if CHEPP_USE_TB
        const std::string p{path};
        if (p.empty()) { // unloads the tables
            tb_init("");
            return {};
        }
        if (!std::filesystem::exists(p)) {
            return fail(Errc::TablebasePath, fmt::format("{} does not exist", p));
        }
        if (!tb_init(p.c_str())) {
            return fail(Errc::TablebasePath, p);
        }
        return {};
#else
        return fail(Errc::TablebaseUnavailable, std::string{path});
#endif
    }

    unsigned
    tb_max_pieces() {
#if CHEPP_USE_TB
        return TB_LARGEST;
#else
        return 0;
#endif
    }

    std::optional<TbWdl>
    probe_wdl(const Position& pos) {
#if CHEPP_USE_TB
        if (TB_LARGEST == 0 || pos.castling_rights().has_any() || pos.halfmove_clock() != 0 ||
            static_cast<unsigned>(pos.occupancy().popcount()) > TB_LARGEST) {
            return std::nullopt;
        }
        const unsigned ep_sq = pos.ep_square() == NO_SQUARE ? 0 : static_cast<unsigned>(idx(pos.ep_square()));
        const unsigned res = tb_probe_wdl(pos.occupancy(WHITE).value(),
                            pos.occupancy(BLACK).value(),
                            pos.occupancy(KING).value(),
                            pos.occupancy(QUEEN).value(),
                            pos.occupancy(ROOK).value(),
                            pos.occupancy(BISHOP).value(),
                            pos.occupancy(KNIGHT).value(),
                            pos.occupancy(PAWN).value(),
                            pos.halfmove_clock(),
                            pos.castling_rights().mask(),
                            ep_sq,
                            pos.side_to_move() == WHITE);
        if (res == TB_RESULT_FAILED) {
            return std::nullopt;
        }
        return static_cast<TbWdl>(res);
#else
        (void)pos;
        return std::nullopt;
#endif
    }

    std::optional<TbRootMove>
    probe_root(const Position& pos) {
#if CHEPP_USE_TB
        if (TB_LARGEST == 0 || pos.castling_rights().has_any() ||
            static_cast<unsigned>(pos.occupancy().popcount()) > TB_LARGEST) {
            return std::nullopt;
        }
        const unsigned ep_sq = pos.ep_square() == NO_SQUARE ? 0 : static_cast<unsigned>(idx(pos.ep_square()));
        const unsigned res   = tb_probe_root(pos.occupancy(WHITE).value(),
                                           pos.occupancy(BLACK).value(),
                                           pos.occupancy(KING).value(),
                                           pos.occupancy(QUEEN).value(),
                                           pos.occupancy(ROOK).value(),
                                           pos.occupancy(BISHOP).value(),
                                           pos.occupancy(KNIGHT).value(),
                                           pos.occupancy(PAWN).value(),
                                           pos.halfmove_clock(),
                                           pos.castling_rights().mask(),
                                           ep_sq,
                                           pos.side_to_move() == WHITE,
                                           nullptr);
        if (res == TB_RESULT_FAILED || res == TB_RESULT_CHECKMATE || res == TB_RESULT_STALEMATE) {
            return std::nullopt;
        }

        const auto from = to_enum<Square>(TB_GET_FROM(res));
        const auto to   = to_enum<Square>(TB_GET_TO(res));
        PieceType  promo = NO_PIECE_TYPE;
        switch (TB_GET_PROMOTES(res)) {
            case TB_PROMOTES_QUEEN: promo = QUEEN; break;
            case TB_PROMOTES_ROOK: promo = ROOK; break;
            case TB_PROMOTES_BISHOP: promo = BISHOP; break;
            case TB_PROMOTES_KNIGHT: promo = KNIGHT; break;
            default: break;
        }
        for (const Move m : legal_moves(pos)) {
            if (m.from_sq() != from || m.to_sq() != to) continue;
            if ((m.type_of() == PROMOTION) != (promo != NO_PIECE_TYPE)) continue;
            if (m.type_of() == PROMOTION && m.promotion_type() != promo) continue;
            return TbRootMove{m, static_cast<TbWdl>(TB_GET_WDL(res)), TB_GET_DTZ(res)};
        }
        return std::nullopt;
#else
        (void)pos;
        return std::nullopt;
#endif
    }
} // namespace chepp