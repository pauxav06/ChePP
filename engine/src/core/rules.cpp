#include "rules.h"

namespace chepp {

bool
is_insufficient_material(const Position& pos) {
    if (pos.occupancy(QUEEN, ROOK, PAWN) != Bitboard::empty()) {
        return false;
    }

    const int white_bishops{pos.occupancy(WHITE, BISHOP).popcount()};
    const int black_bishops{pos.occupancy(BLACK, BISHOP).popcount()};
    const int white_knights{pos.occupancy(WHITE, KNIGHT).popcount()};
    const int black_knights{pos.occupancy(BLACK, KNIGHT).popcount()};

    const int total_minor{white_bishops + black_bishops + white_knights + black_knights};

    if (total_minor == 0) {
        return true;
    }
    if (total_minor == 1 && (white_bishops + black_bishops) == 1) {
        return true;
    }
    if (total_minor == 1 && (white_knights + black_knights) == 1) {
        return true;
    }

    // King and Bishop vs King and Bishop (on same color)
    if (total_minor == 2 && white_bishops == 1 && black_bishops == 1) {
        auto get_bishop_square_color = [&](const Color color) {
            if (const Bitboard occ{pos.occupancy(color, BISHOP)}; occ != bb::empty()) {
                const Square sq = to_enum<Square>(occ.get_lsb());
                return static_cast<int>((idx(file_of(sq)) + idx(rank_of(sq))) % 2);
            }
            return -1;
        };

        const int white_color{get_bishop_square_color(WHITE)};
        const int black_color{get_bishop_square_color(BLACK)};
        return white_color != -1 && white_color == black_color;
    }

    return false;
}

} // namespace chepp
