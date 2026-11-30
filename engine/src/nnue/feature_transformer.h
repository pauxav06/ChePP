#ifndef CHEPP_FEATURE_TRANSFORMER_H
#define CHEPP_FEATURE_TRANSFORMER_H

#include "utils.h"
#include <utility>

namespace chepp::nnue {
    struct FeatureTransformer {
        static constexpr auto MaxChanges = 32;
        using FeatureT                   = uint16_t;
        using RetT                       = ArrayList<FeatureT, MaxChanges>;

        static constexpr size_t n_features_v = 32 * 11 * 64;

        static bool
        needs_refresh(const Position& prev, const Position& cur, const Color view) {
            return prev.ksq(view) != cur.ksq(view);
        }

        static std::pair<RetT, RetT>
        get_incremental_features(const Position& prev, const Position& cur, const Color side) {
            std::pair<RetT, RetT> res{};
            for (const Color color : COLORS) {
                for (const auto sq : prev.occupancy(color) ^ cur.occupancy(color)) {
                    if (prev.occupancy(color).is_set(sq)) {
                        res.second.push_back(get_index(side, prev.ksq(side), sq, prev.piece_at(sq)));
                    } else {
                        res.first.push_back(get_index(side, cur.ksq(side), sq, cur.piece_at(sq)));
                    }
                }
            }
            return res;
        }

        // one bitboard per piece (color, type), the board state a refresh cache entry was built from
        using PieceBoards = std::array<Bitboard, N_PIECES>;

        static PieceBoards
        piece_boards(const Position& pos) {
            PieceBoards res{};
            for (const Color color : COLORS) {
                for (const PieceType pt : PIECE_TYPES) {
                    res[idx(make_piece(color, pt))] = pos.occupancy(color, pt);
                }
            }
            return res;
        }

        // Features to add and remove to go from `cached` to `pos`, both seen from `side` with the
        // king of `side` on the same square.
        static std::pair<RetT, RetT>
        get_cache_diff(const PieceBoards& cached, const PieceBoards& current, const Square ksq, const Color side) {
            std::pair<RetT, RetT> res{};
            for (const Color color : COLORS) {
                for (const PieceType pt : PIECE_TYPES) {
                    const Piece piece = make_piece(color, pt);
                    for (const Square sq : current[idx(piece)] & ~cached[idx(piece)]) {
                        res.first.push_back(get_index(side, ksq, sq, piece));
                    }
                    for (const Square sq : cached[idx(piece)] & ~current[idx(piece)]) {
                        res.second.push_back(get_index(side, ksq, sq, piece));
                    }
                }
            }
            return res;
        }

      private:

        static constexpr std::array<FeatureT, N_SQUARES> WKSqH = {0,  1,  2,  3,  3,  2,  1,  0,  4,  5,  6,  7,  7,  6,  5,  4,
                                            8,  9,  10, 11, 11, 10, 9,  8,  12, 13, 14, 15, 15, 14, 13, 12,
                                            16, 17, 18, 19, 19, 18, 17, 16, 20, 21, 22, 23, 23, 22, 21, 20,
                                            24, 25, 26, 27, 27, 26, 25, 24, 28, 29, 30, 31, 31, 30, 29, 28};
        static int
        king_square_index(Square ksq) {
            return WKSqH[idx(ksq)];
        }

        static FeatureT
        get_index(Color view, Square king_square, Square piece_square, Piece piece) {
            auto relative_piece_square = (view == WHITE ? piece_square : flip_rank(piece_square));
            auto relative_king_square  = (view == WHITE ? king_square : flip_rank(king_square));
            if (file_of(king_square) > FILE_D) {
                relative_piece_square = flip_file(relative_piece_square);
            }
            const PieceType pt        = type_of(piece);
            const int       piece_idx = pt == KING ? 0 : 1 + static_cast<int>(idx(pt)) * 2 + (color_of(piece) == view ? 0 : 1);
            // bucket major, as the trainer's factoriser needs: bucket * 704 + plane * 64 + square
            auto res{king_square_index(relative_king_square) * 11 * 64 + piece_idx * 64 +
                     static_cast<int>(idx(relative_piece_square))};
            assert(res >= 0 && res <= std::numeric_limits<FeatureT>::max());
            return static_cast<FeatureT>(res);
        }
    };
} // namespace chepp::nnue

#endif // CHEPP_FEATURE_TRANSFORMER_H
