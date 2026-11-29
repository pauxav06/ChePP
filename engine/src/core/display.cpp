#include "display.h"

#include "uci_notation.h"

namespace chepp {

std::string
to_diagram(const Position& pos) {
    std::string res{};
    res.reserve(400);
    auto out = std::back_inserter(res);

    fmt::format_to(out,
                   "Position\n"
                   "Side to move: {}\n"
                   "Castling rights: {}\n"
                   "EP square: {}\n"
                   "Zobrist hash: {:#X}\n",
                   uci::text(pos.side_to_move()),
                   uci::text(pos.castling_rights()),
                   uci::text(pos.ep_square()),
                   pos.hash());

    for (const Rank r : RANKS) {
        const Rank rank = flip_rank(r);
        fmt::format_to(out, "{} ", uci::text(rank));
        for (const File file : FILES) {
            fmt::format_to(out, "{} ", uci::text(pos.piece_at(make_square(file, rank))));
        }
        fmt::format_to(out, "\n");
    }

    fmt::format_to(out,
                   "  a b c d e f g h \n"
                   "Fen: {}",
                   uci::text(to_fen(pos)));
    return res;
}

} // namespace chepp
