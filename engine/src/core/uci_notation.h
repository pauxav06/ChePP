#ifndef CHEPP_UCI_NOTATION_H
#define CHEPP_UCI_NOTATION_H

// UCI notation: squares "e4", moves "e2e4" / "e7e8q", FEN, and their parsers.

#include "notation.h"
#include "types.h"

#include <charconv>
#include <sstream>

namespace chepp::uci {

struct Protocol {};

template <typename T>
[[nodiscard]] constexpr notation::Text<Protocol, T>
text(const T& value) {
    return {value};
}

template <typename T>
[[nodiscard]] std::string
to_string(const T& value) {
    return notation::to_string<Protocol>(value);
}

template <typename T, typename... Context>
[[nodiscard]] Result<T>
parse(const std::string_view s, const Context&... context) {
    return notation::parse<Protocol, T>(s, context...);
}

// Board state needed to tell en passant and castling apart from normal moves.
struct MoveContext {
    const std::array<Piece, N_SQUARES>& pieces;
    Square                              ep_square;
    CastlingRights                      castling_rights;
};

namespace detail {
    // Enums printed as a single character, the NO_ value as '-'.
    template <typename E>
    struct CharNotation {
        static void
        format(std::string& out, const E e, const std::string_view chars) {
            out.push_back(chars.at(idx(e)));
        }

        static Result<E>
        parse(const std::string_view s, const std::string_view chars, const Errc code) {
            if (s.size() == 1) {
                if (const auto i = chars.find(s[0]); i != std::string_view::npos) {
                    return to_enum<E>(i);
                }
            }
            return fail(code, fmt::format("'{}', expected one of '{}'", s, chars));
        }
    };
} // namespace detail

} // namespace chepp::uci

namespace chepp::notation {

template <>
struct Notation<uci::Protocol, Color> : uci::detail::CharNotation<Color> {
    static constexpr std::string_view chars = "wb-";
    static void format(std::string& out, const Color c) { CharNotation::format(out, c, chars); }
    static Result<Color> parse(const std::string_view s) { return CharNotation::parse(s, chars, Errc::InvalidColor); }
};

template <>
struct Notation<uci::Protocol, File> : uci::detail::CharNotation<File> {
    static constexpr std::string_view chars = "abcdefgh-";
    static void format(std::string& out, const File f) { CharNotation::format(out, f, chars); }
    static Result<File> parse(const std::string_view s) { return CharNotation::parse(s, chars, Errc::InvalidFile); }
};

template <>
struct Notation<uci::Protocol, Rank> : uci::detail::CharNotation<Rank> {
    static constexpr std::string_view chars = "12345678-";
    static void format(std::string& out, const Rank r) { CharNotation::format(out, r, chars); }
    static Result<Rank> parse(const std::string_view s) { return CharNotation::parse(s, chars, Errc::InvalidRank); }
};

template <>
struct Notation<uci::Protocol, PieceType> : uci::detail::CharNotation<PieceType> {
    static constexpr std::string_view chars = "pnbrqk-";
    static void format(std::string& out, const PieceType pt) { CharNotation::format(out, pt, chars); }
    static Result<PieceType> parse(const std::string_view s) { return CharNotation::parse(s, chars, Errc::InvalidPieceType); }
};

template <>
struct Notation<uci::Protocol, Piece> : uci::detail::CharNotation<Piece> {
    static constexpr std::string_view chars = "PpNnBbRrQqKk-";
    static void format(std::string& out, const Piece pc) { CharNotation::format(out, pc, chars); }
    static Result<Piece> parse(const std::string_view s) { return CharNotation::parse(s, chars, Errc::InvalidPiece); }
};

template <>
struct Notation<uci::Protocol, Square> {
    static void
    format(std::string& out, const Square sq) {
        if (sq == NO_SQUARE) {
            out.push_back('-');
            return;
        }
        Notation<uci::Protocol, File>::format(out, file_of(sq));
        Notation<uci::Protocol, Rank>::format(out, rank_of(sq));
    }

    static Result<Square>
    parse(const std::string_view s) {
        if (s == "-") {
            return NO_SQUARE;
        }
        if (s.size() != 2) {
            return fail(Errc::InvalidSquare, fmt::format("'{}'", s));
        }
        const auto file = Notation<uci::Protocol, File>::parse(s.substr(0, 1));
        const auto rank = Notation<uci::Protocol, Rank>::parse(s.substr(1, 1));
        if (!file.has_value() || !rank.has_value() || *file == NO_FILE || *rank == NO_RANK) {
            return fail(Errc::InvalidSquare, fmt::format("'{}'", s));
        }
        return make_square(*file, *rank);
    }
};

template <>
struct Notation<uci::Protocol, CastlingRights> {
    // indexed by mask
    static constexpr std::array<std::string_view, CastlingRights::NComb> strings = {
        "-", "K", "Q", "KQ", "k", "Kk", "Qk", "KQk", "q", "Kq", "Qq", "KQq", "kq", "Kkq", "Qkq", "KQkq"};

    static void
    format(std::string& out, const CastlingRights cr) {
        out.append(strings.at(cr.mask()));
    }

    static Result<CastlingRights>
    parse(const std::string_view s) {
        const auto it = ranges::find(strings, s);
        if (it == strings.end()) {
            return fail(Errc::InvalidCastlingRights, fmt::format("'{}'", s));
        }
        return CastlingRights(std::distance(strings.begin(), it));
    }
};

template <>
struct Notation<uci::Protocol, Move> {
    static void
    format(std::string& out, const Move move) {
        Notation<uci::Protocol, Square>::format(out, move.from_sq());
        Notation<uci::Protocol, Square>::format(out, move.to_sq());
        if (move.type_of() == PROMOTION) {
            Notation<uci::Protocol, PieceType>::format(out, move.promotion_type());
        }
    }

    static Result<Move>
    parse(const std::string_view s, const uci::MoveContext& ctx) {
        auto err = [&](const std::string_view msg) { return fail(Errc::InvalidMove, fmt::format("'{}': {}", s, msg)); };
        if (s.size() != 4 && s.size() != 5) {
            return err("expected 4 or 5 characters");
        }
        const auto from = Notation<uci::Protocol, Square>::parse(s.substr(0, 2));
        const auto to   = Notation<uci::Protocol, Square>::parse(s.substr(2, 2));
        if (!from || *from == NO_SQUARE) {
            return err("bad from square");
        }
        if (!to || *to == NO_SQUARE) {
            return err("bad to square");
        }

        if (s.size() == 5) {
            const auto pt = Notation<uci::Protocol, PieceType>::parse(s.substr(4, 1));
            if (!pt || *pt == NO_PIECE_TYPE) {
                return err("bad promotion piece");
            }
            return Move::make<PROMOTION>(*from, *to, *pt);
        }

        const Piece moved = ctx.pieces[idx(*from)];

        if (moved != NO_PIECE && type_of(moved) == PAWN && ctx.ep_square == *to) {
            return Move::make<EN_PASSANT>(*from, *to);
        }

        if (moved != NO_PIECE && type_of(moved) == KING) {
            for (const CastlingType ct : CASTLING_TYPES) {
                if (!ctx.castling_rights.has(ct) || color_of(moved) != color_of(ct)) {
                    continue;
                }
                const auto [k_from, k_to] = king_move(ct);
                const auto [r_from, _]    = rook_move(ct);
                if (ctx.pieces[idx(r_from)] == make_piece(color_of(ct), ROOK) && *from == k_from && *to == k_to) {
                    return Move::make<CASTLING>(k_from, k_to, ct);
                }
            }
        }

        return Move::make<NORMAL>(*from, *to);
    }
};

template <>
struct Notation<uci::Protocol, Fen> {
    static void
    format(std::string& out, const Fen& fen) {
        auto it = std::back_inserter(out);
        for (Rank rank = RANK_8;; --rank) {
            int empty = 0;
            for (const File file : FILES) {
                const Piece pc = fen.pieces[idx(make_square(file, rank))];
                if (pc == NO_PIECE) {
                    ++empty;
                    continue;
                }
                if (empty > 0) {
                    fmt::format_to(it, "{}", empty);
                    empty = 0;
                }
                Notation<uci::Protocol, Piece>::format(out, pc);
            }
            if (empty > 0) {
                fmt::format_to(it, "{}", empty);
            }
            if (rank == RANK_1) {
                break;
            }
            out.push_back('/');
        }
        fmt::format_to(it,
                       " {} {} {} {} {}",
                       uci::text(fen.color),
                       uci::text(fen.crs),
                       uci::text(fen.ep_square),
                       fen.halfmove,
                       fen.fullmove);
    }

    static Result<Fen>
    parse(const std::string_view s) {
        auto err = [](const std::string& msg) { return fail(Errc::InvalidFen, msg); };

        std::string        board, color, castling, ep, halfmove, fullmove;
        std::istringstream iss{std::string(s)};
        if (!(iss >> board >> color >> castling >> ep >> halfmove >> fullmove)) {
            return err("expected 6 fields");
        }

        Fen fen{};
        int file = 0;
        int rank = 7;
        for (const char c : board) {
            if (c == '/') {
                if (file != 8 || rank == 0) {
                    return err("each rank must have exactly 8 squares");
                }
                --rank;
                file = 0;
            } else if (c >= '1' && c <= '8') {
                file += c - '0';
                if (file > 8) {
                    return err("rank overflow");
                }
            } else {
                const auto pc = Notation<uci::Protocol, Piece>::parse({&c, 1});
                if (!pc || *pc == NO_PIECE) {
                    return err(fmt::format("invalid piece '{}'", c));
                }
                if (file >= 8) {
                    return err("rank overflow");
                }
                fen.pieces[idx(make_square(to_enum<File>(file), to_enum<Rank>(rank)))] = *pc;
                ++file;
            }
        }
        if (rank != 0 || file != 8) {
            return err("expected 8 ranks of 8 squares");
        }

        const auto side = Notation<uci::Protocol, Color>::parse(color);
        if (!side || *side == NO_COLOR) {
            return err(fmt::format("invalid side to move '{}'", color));
        }
        fen.color = *side;

        const auto crs = Notation<uci::Protocol, CastlingRights>::parse(castling);
        if (!crs.has_value()) {
            return err(fmt::to_string(crs.error()));
        }
        fen.crs = *crs;

        const auto ep_square = Notation<uci::Protocol, Square>::parse(ep);
        if (!ep_square.has_value()) {
            return err(fmt::to_string(ep_square.error()));
        }
        fen.ep_square = *ep_square;

        auto parse_int = [](const std::string& str, uint16_t& out) {
            const auto [ptr, ec] = std::from_chars(str.data(), str.data() + str.size(), out);
            return ec == std::errc{} && ptr == str.data() + str.size();
        };
        if (!parse_int(halfmove, fen.halfmove)) {
            return err(fmt::format("invalid halfmove clock '{}'", halfmove));
        }
        if (!parse_int(fullmove, fen.fullmove) || fen.fullmove < 1) {
            return err(fmt::format("invalid fullmove number '{}'", fullmove));
        }
        return fen;
    }
};

} // namespace chepp::notation

#endif // CHEPP_UCI_NOTATION_H
