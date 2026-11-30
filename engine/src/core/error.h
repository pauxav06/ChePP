#ifndef CHEPP_ERROR_H
#define CHEPP_ERROR_H

#include "expected.h"
#include "format.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace chepp {

enum class Errc : std::uint8_t {
    // notation
    InvalidColor,
    InvalidFile,
    InvalidRank,
    InvalidSquare,
    InvalidPieceType,
    InvalidPiece,
    InvalidCastlingRights,
    InvalidMove,
    InvalidFen,
    // position
    IllegalMove,
    InvalidPosition,
    // nnue
    LayerNotRegistered,
    TruncatedNetwork,
    TrailingNetworkData,
    // tablebases
    TablebasePath,
    TablebaseUnavailable,
    // uci options
    UnknownOption,
    InvalidOptionValue,
    OptionFailed,
};

[[nodiscard]] constexpr std::string_view
describe(const Errc code) noexcept {
    switch (code) {
        case Errc::InvalidColor: return "invalid color";
        case Errc::InvalidFile: return "invalid file";
        case Errc::InvalidRank: return "invalid rank";
        case Errc::InvalidSquare: return "invalid square";
        case Errc::InvalidPieceType: return "invalid piece type";
        case Errc::InvalidPiece: return "invalid piece";
        case Errc::InvalidCastlingRights: return "invalid castling rights";
        case Errc::InvalidMove: return "invalid move";
        case Errc::InvalidFen: return "invalid fen";
        case Errc::IllegalMove: return "illegal move";
        case Errc::InvalidPosition: return "invalid position";
        case Errc::LayerNotRegistered: return "layer not registered";
        case Errc::TruncatedNetwork: return "truncated network";
        case Errc::TrailingNetworkData: return "trailing network data";
        case Errc::TablebasePath: return "cannot load tablebases from path";
        case Errc::TablebaseUnavailable: return "tablebases are not enabled in this build";
        case Errc::UnknownOption: return "unknown option";
        case Errc::InvalidOptionValue: return "invalid option value";
        case Errc::OptionFailed: return "option failed";
    }
    return "unknown error";
}

struct Error {
    Errc        code;
    std::string detail{}; // what was rejected and why, for humans

    [[nodiscard]] bool operator==(const Errc other) const noexcept { return code == other; }
};

template <typename T>
using Result = tl::expected<T, Error>;

[[nodiscard]] inline tl::unexpected<Error>
fail(const Errc code, std::string detail = {}) {
    return tl::unexpected<Error>{Error{code, std::move(detail)}};
}

} // namespace chepp

// "invalid fen: expected 6 fields"
template <>
struct fmt::formatter<chepp::Error> : fmt::formatter<std::string_view> {
    auto
    format(const chepp::Error& e, fmt::format_context& ctx) const {
        const auto text = e.detail.empty() ? std::string{chepp::describe(e.code)}
                                           : fmt::format("{}: {}", chepp::describe(e.code), e.detail);
        return fmt::formatter<std::string_view>::format(text, ctx);
    }
};

#endif // CHEPP_ERROR_H
