#ifndef CHEPP_NOTATION_H
#define CHEPP_NOTATION_H

#include "error.h"

#include <string>
#include <string_view>

namespace chepp::notation {

// Text representation of T in a given protocol (e.g. uci::Protocol). Specializations provide
//   static void      format(std::string& out, const T& value);  // appends to out
//   static Result<T> parse(std::string_view text, const Context&... context);
template <typename Protocol, typename T>
struct Notation;

// Formats `value` with Notation<Protocol, T> when passed to fmt.
template <typename Protocol, typename T>
struct Text {
    T value;
};

template <typename Protocol, typename T>
[[nodiscard]] std::string
to_string(const T& value) {
    std::string out;
    Notation<Protocol, T>::format(out, value);
    return out;
}

template <typename Protocol, typename T, typename... Context>
[[nodiscard]] Result<T>
parse(const std::string_view text, const Context&... context) {
    return Notation<Protocol, T>::parse(text, context...);
}

} // namespace chepp::notation

template <typename Protocol, typename T>
struct fmt::formatter<chepp::notation::Text<Protocol, T>> : fmt::formatter<std::string_view> {
    auto
    format(const chepp::notation::Text<Protocol, T>& text, fmt::format_context& ctx) const {
        std::string out;
        chepp::notation::Notation<Protocol, T>::format(out, text.value);
        return fmt::formatter<std::string_view>::format(out, ctx);
    }
};

#endif // CHEPP_NOTATION_H
