#ifndef TYPES_H_INCLUDED
#define TYPES_H_INCLUDED

#include "format.h"
#include "ranges.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <charconv>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
#include <functional>
#include <limits>

#define SG14_INPLACE_VECTOR_THROW(x) \
    do {\
        fmt::println(stderr, "{}", #x);\
        std::abort();\
    } while (0)

#include "inplace_vector.h"

#include "expected.h"
#include "hedley.h"

// TODO replace calls to format_to to format_to_n
namespace chepp {
    using namespace std::literals;

    template <typename T, std::size_t N>
    using ArrayList = sg14::inplace_vector<T, N>;

    using Usize = std::size_t;
    using U8 = std::uint8_t;
    using U16 = std::uint16_t;
    using U32 = std::uint32_t;
    using U64 = std::uint64_t;
    using Isize = std::ptrdiff_t;
    using I8 = std::int8_t;
    using I16 = std::int16_t;
    using I32 = std::int32_t;
    using I64 = std::int64_t;

    template <typename... T>
    using Map = std::unordered_map<T...>;

    template <typename T>
    using Lazy = std::function<T()>;

    template <typename E>
        requires std::is_enum_v<E>
    [[nodiscard]] constexpr Usize
    idx(const E e) noexcept {
        return static_cast<Usize>(static_cast<std::underlying_type_t<E>>(e));
    }

    template <typename E, std::integral I>
        requires std::is_enum_v<E>
    [[nodiscard]] constexpr E
    to_enum(const I i) noexcept {
        return static_cast<E>(i);
    }

    // Explicit bool -> number, for formulas that count conditions.
    template <std::integral I = int>
    [[nodiscard]] constexpr I
    as_int(const bool b) noexcept {
        return b ? I{1} : I{0};
    }

    template <typename T, Usize N>
    [[nodiscard]] constexpr std::array<T, N>
    filled(const T& value) noexcept {
        std::array<T, N> res{};
        res.fill(value);
        return res;
    }

    // Enums with ++ / -- and an EnumRange.
    template <typename E>
    inline constexpr bool enable_enum_ops = false;

    template <typename E>
        requires enable_enum_ops<E>
    constexpr E&
    operator++(E& e) noexcept {
        return e = to_enum<E>(idx(e) + 1);
    }

    template <typename E>
        requires enable_enum_ops<E>
    constexpr E&
    operator--(E& e) noexcept {
        return e = to_enum<E>(idx(e) - 1);
    }

    // [first, last)
    template <typename E>
        requires enable_enum_ops<E>
    struct EnumRange {
        E first;
        E last;

        struct iterator {
            Usize value;

            constexpr E
            operator*() const noexcept {
                return to_enum<E>(value);
            }
            constexpr iterator&
            operator++() noexcept {
                ++value;
                return *this;
            }
            constexpr bool
            operator==(const iterator&) const noexcept = default;
        };

        [[nodiscard]] constexpr iterator
        begin() const noexcept {
            return {idx(first)};
        }
        [[nodiscard]] constexpr iterator
        end() const noexcept {
            return {idx(last)};
        }
    };

    enum class Color : U8 { WHITE, BLACK, NO_COLOR };
    using enum Color;
    template <>
    inline constexpr bool enable_enum_ops<Color> = true;
    inline constexpr Usize N_COLORS = 2;
    inline constexpr EnumRange<Color> COLORS{WHITE, NO_COLOR};

    [[nodiscard]] constexpr Color
    operator~(const Color c) noexcept {
        assert(c != NO_COLOR);
        return to_enum<Color>(idx(c) ^ 1);
    }

    enum class File : U8 { FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H, NO_FILE };
    using enum File;
    template <>
    inline constexpr bool enable_enum_ops<File> = true;
    inline constexpr Usize N_FILES = 8;
    inline constexpr EnumRange<File> FILES{FILE_A, NO_FILE};

    enum class Rank : U8 { RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8, NO_RANK };
    using enum Rank;
    template <>
    inline constexpr bool enable_enum_ops<Rank> = true;
    inline constexpr Usize N_RANKS = 8;
    inline constexpr EnumRange<Rank> RANKS{RANK_1, NO_RANK};

    // clang-format off
    enum class Square : U8 {
        A1, B1, C1, D1, E1, F1, G1, H1,
        A2, B2, C2, D2, E2, F2, G2, H2,
        A3, B3, C3, D3, E3, F3, G3, H3,
        A4, B4, C4, D4, E4, F4, G4, H4,
        A5, B5, C5, D5, E5, F5, G5, H5,
        A6, B6, C6, D6, E6, F6, G6, H6,
        A7, B7, C7, D7, E7, F7, G7, H7,
        A8, B8, C8, D8, E8, F8, G8, H8,
        NO_SQUARE
    };
    // clang-format on
    using enum Square;
    template <>
    inline constexpr bool enable_enum_ops<Square> = true;
    inline constexpr Usize N_SQUARES = 64;
    inline constexpr EnumRange<Square> SQUARES{A1, NO_SQUARE};

    [[nodiscard]] constexpr Square
    make_square(const File f, const Rank r) noexcept {
        return to_enum<Square>(idx(f) + (idx(r) << 3));
    }
    [[nodiscard]] constexpr File
    file_of(const Square sq) noexcept {
        return to_enum<File>(idx(sq) & 7);
    }
    [[nodiscard]] constexpr Rank
    rank_of(const Square sq) noexcept {
        return to_enum<Rank>(idx(sq) >> 3);
    }
    // A1 <-> A8
    [[nodiscard]] constexpr Square
    flip_rank(const Square sq) noexcept {
        return to_enum<Square>(idx(sq) ^ 56);
    }
    // A1 <-> H1
    [[nodiscard]] constexpr Square
    flip_file(const Square sq) noexcept {
        return to_enum<Square>(idx(sq) ^ 7);
    }
    [[nodiscard]] constexpr Rank
    flip_rank(const Rank r) noexcept {
        return to_enum<Rank>(7 - idx(r));
    }
    [[nodiscard]] constexpr Rank
    relative_rank(const Color c, const Rank r) noexcept {
        return c == WHITE ? r : flip_rank(r);
    }

    enum class PieceType : U8 { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_PIECE_TYPE };
    using enum PieceType;
    template <>
    inline constexpr bool enable_enum_ops<PieceType> = true;
    inline constexpr Usize N_PIECE_TYPES = 6;
    inline constexpr EnumRange<PieceType> PIECE_TYPES{PAWN, NO_PIECE_TYPE};

    inline constexpr std::array<int, N_PIECE_TYPES> PIECE_TYPE_VALUES{100, 300, 325, 500, 900, 20000};

    [[nodiscard]] constexpr int
    piece_value(const PieceType pt) noexcept {
        return PIECE_TYPE_VALUES[idx(pt)];
    }

    // color in bit 0, piece type in the bits above
    enum class Piece : U8 {
        W_PAWN, B_PAWN, W_KNIGHT, B_KNIGHT, W_BISHOP, B_BISHOP,
        W_ROOK, B_ROOK, W_QUEEN, B_QUEEN, W_KING, B_KING,
        NO_PIECE
    };
    using enum Piece;
    template <>
    inline constexpr bool enable_enum_ops<Piece> = true;
    inline constexpr Usize N_PIECES = 12;
    inline constexpr EnumRange<Piece> PIECES{W_PAWN, NO_PIECE};

    [[nodiscard]] constexpr Piece
    make_piece(const Color c, const PieceType pt) noexcept {
        return to_enum<Piece>(idx(c) + (idx(pt) << 1));
    }
    [[nodiscard]] constexpr PieceType
    type_of(const Piece pc) noexcept {
        return to_enum<PieceType>(idx(pc) >> 1);
    }
    [[nodiscard]] constexpr Color
    color_of(const Piece pc) noexcept {
        return to_enum<Color>(idx(pc) & 1);
    }
    [[nodiscard]] constexpr int
    piece_value(const Piece pc) noexcept {
        return piece_value(type_of(pc));
    }

    // value = square index offset of one step in that direction (wraps around board edges)
    enum class Direction : I8 {
        NORTH        = 8,
        EAST         = 1,
        SOUTH        = -8,
        WEST         = -1,
        NORTH_EAST   = 9,
        NORTH_WEST   = 7,
        SOUTH_EAST   = -7,
        SOUTH_WEST   = -9,
        NO_DIRECTION = 0
    };
    using enum Direction;

    [[nodiscard]] constexpr int
    offset(const Direction d) noexcept {
        return static_cast<int>(d);
    }

    // The caller keeps the result on the board.
    [[nodiscard]] constexpr Square
    operator+(const Square sq, const Direction d) noexcept {
        return to_enum<Square>(static_cast<int>(idx(sq)) + offset(d));
    }
    [[nodiscard]] constexpr Square
    operator-(const Square sq, const Direction d) noexcept {
        return to_enum<Square>(static_cast<int>(idx(sq)) - offset(d));
    }

    inline constexpr std::array dir_table{
        SOUTH_WEST, SOUTH, SOUTH_EAST, WEST, NO_DIRECTION, EAST, NORTH_WEST, NORTH, NORTH_EAST};
    constexpr Direction
    direction_from(const Square a, const Square b) {
        assert(a != NO_SQUARE && b != NO_SQUARE);

        const auto dr = static_cast<int>(idx(rank_of(b))) - static_cast<int>(idx(rank_of(a)));
        const auto df = static_cast<int>(idx(file_of(b))) - static_cast<int>(idx(file_of(a)));
        const auto nr = (dr > 0) - (dr < 0);
        const auto nf = (df > 0) - (df < 0);

        const auto i = (nr + 1) * 3 + (nf + 1);
        assert(i >= 0);
        return dir_table.at(static_cast<std::size_t>(i));
    }

    template <Direction d>
    constexpr auto inverse_dir = static_cast<Direction>(-offset(d));

    template <Color c, Direction d>
    constexpr Direction relative_dir = c == WHITE ? d : inverse_dir<d>;

    enum class CastlingSide : U8 { KINGSIDE, QUEENSIDE };
    using enum CastlingSide;

    struct FromTo {
        Square from, to;
    };

    // color in bit 1, side in bit 0
    enum class CastlingType : U8 { WHITE_KINGSIDE, WHITE_QUEENSIDE, BLACK_KINGSIDE, BLACK_QUEENSIDE, NO_CASTLING_TYPE };
    using enum CastlingType;
    template <>
    inline constexpr bool enable_enum_ops<CastlingType> = true;
    inline constexpr Usize N_CASTLING_TYPES = 4;
    inline constexpr EnumRange<CastlingType> CASTLING_TYPES{WHITE_KINGSIDE, NO_CASTLING_TYPE};

    [[nodiscard]] constexpr CastlingType
    make_castling_type(const Color c, const CastlingSide side) noexcept {
        return to_enum<CastlingType>((idx(c) << 1) + idx(side));
    }
    [[nodiscard]] constexpr Color
    color_of(const CastlingType ct) noexcept {
        assert(ct != NO_CASTLING_TYPE);
        return to_enum<Color>(idx(ct) >> 1);
    }
    [[nodiscard]] constexpr CastlingSide
    side_of(const CastlingType ct) noexcept {
        assert(ct != NO_CASTLING_TYPE);
        return to_enum<CastlingSide>(idx(ct) & 1);
    }
    [[nodiscard]] constexpr U8
    castling_mask(const CastlingType ct) noexcept {
        assert(ct != NO_CASTLING_TYPE);
        return static_cast<U8>(1 << idx(ct));
    }

    inline constexpr std::array<FromTo, N_CASTLING_TYPES> CASTLING_KING_MOVES{{{E1, G1}, {E1, C1}, {E8, G8}, {E8, C8}}};
    inline constexpr std::array<FromTo, N_CASTLING_TYPES> CASTLING_ROOK_MOVES{{{H1, F1}, {A1, D1}, {H8, F8}, {A8, D8}}};

    [[nodiscard]] constexpr FromTo
    king_move(const CastlingType ct) noexcept {
        return CASTLING_KING_MOVES[idx(ct)];
    }
    [[nodiscard]] constexpr FromTo
    rook_move(const CastlingType ct) noexcept {
        return CASTLING_ROOK_MOVES[idx(ct)];
    }

    struct Move;

    struct CastlingRights {
        using MaskT                        = uint8_t;
        static constexpr std::size_t NComb = 16;

        constexpr CastlingRights() : m_mask(0) {
        }

        template <std::integral I>
        constexpr explicit CastlingRights(const I mask) noexcept : m_mask(static_cast<MaskT>(mask & 0b1111)) {
        }

        constexpr explicit CastlingRights(const std::initializer_list<CastlingType> types) noexcept : m_mask(0) {
            for (const auto t : types) m_mask |= castling_mask(t);
        }

        constexpr explicit CastlingRights(const Color c) noexcept
            : CastlingRights{make_castling_type(c, KINGSIDE), make_castling_type(c, QUEENSIDE)} {
        }

        static constexpr CastlingRights
        all() {
            return CastlingRights{0b1111};
        }
        static constexpr CastlingRights
        none() {
            return CastlingRights{0};
        }

        friend constexpr bool
        operator==(const CastlingRights& cr1, const CastlingRights& cr2) noexcept {
            return cr1.m_mask == cr2.m_mask;
        }
        friend constexpr bool
        operator!=(const CastlingRights& cr1, const CastlingRights& cr2) noexcept {
            return cr1.m_mask != cr2.m_mask;
        }

        [[nodiscard]] constexpr bool
        has(const CastlingType t) const noexcept {
            return (m_mask & castling_mask(t)) != 0;
        }

        [[nodiscard]] constexpr bool
        has_any() const noexcept {
            return m_mask != 0;
        }
        [[nodiscard]] constexpr bool
        has_any_color(const Color c) const noexcept {
            return (m_mask & CastlingRights(c).m_mask) != 0;
        }

        constexpr void
        add(const CastlingType t) {
            m_mask |= castling_mask(t);
        }
        constexpr void
        remove(const CastlingType t) {
            m_mask &= static_cast<MaskT>(~castling_mask(t));
        }

        constexpr void
        remove(const CastlingRights other) {
            m_mask &= static_cast<MaskT>(~other.m_mask);
        }
        constexpr void
        keep(const CastlingRights other) {
            m_mask &= other.m_mask;
        }

        [[nodiscard]] constexpr bool
        empty() const {
            return m_mask == 0;
        }

        [[nodiscard]] constexpr MaskT
        mask() const {
            return m_mask;
        }

        [[nodiscard]] constexpr CastlingRights
        lost_from_move(Move move) const;

        MaskT m_mask;
    };

    // Rights lost when a piece moves from or to the square.
    inline constexpr std::array<CastlingRights, N_SQUARES> CASTLING_LOST_TABLE = [] {
        auto res = filled<CastlingRights, N_SQUARES>(CastlingRights{});
        res[idx(E1)] = CastlingRights{WHITE_KINGSIDE, WHITE_QUEENSIDE};
        res[idx(H1)] = CastlingRights{WHITE_KINGSIDE};
        res[idx(A1)] = CastlingRights{WHITE_QUEENSIDE};
        res[idx(E8)] = CastlingRights{BLACK_KINGSIDE, BLACK_QUEENSIDE};
        res[idx(H8)] = CastlingRights{BLACK_KINGSIDE};
        res[idx(A8)] = CastlingRights{BLACK_QUEENSIDE};
        return res;
    }();

    inline constexpr CastlingRights CASTLING_NONE{0};

    inline constexpr CastlingRights CASTLING_K{WHITE_KINGSIDE};
    inline constexpr CastlingRights CASTLING_Q{WHITE_QUEENSIDE};
    inline constexpr CastlingRights CASTLING_k{BLACK_KINGSIDE};
    inline constexpr CastlingRights CASTLING_q{BLACK_QUEENSIDE};

    inline constexpr CastlingRights CASTLING_KQ{WHITE_KINGSIDE, WHITE_QUEENSIDE};
    inline constexpr CastlingRights CASTLING_Kk{WHITE_KINGSIDE, BLACK_KINGSIDE};
    inline constexpr CastlingRights CASTLING_Kq{WHITE_KINGSIDE, BLACK_QUEENSIDE};
    inline constexpr CastlingRights CASTLING_Qk{WHITE_QUEENSIDE, BLACK_KINGSIDE};
    inline constexpr CastlingRights CASTLING_Qq{WHITE_QUEENSIDE, BLACK_QUEENSIDE};
    inline constexpr CastlingRights CASTLING_kq{BLACK_KINGSIDE, BLACK_QUEENSIDE};

    inline constexpr CastlingRights CASTLING_KQk{WHITE_KINGSIDE, WHITE_QUEENSIDE, BLACK_KINGSIDE};
    inline constexpr CastlingRights CASTLING_KQq{WHITE_KINGSIDE, WHITE_QUEENSIDE, BLACK_QUEENSIDE};
    inline constexpr CastlingRights CASTLING_Kkq{WHITE_KINGSIDE, BLACK_KINGSIDE, BLACK_QUEENSIDE};
    inline constexpr CastlingRights CASTLING_Qkq{WHITE_QUEENSIDE, BLACK_KINGSIDE, BLACK_QUEENSIDE};

    inline constexpr CastlingRights CASTLING_KQkq{WHITE_KINGSIDE, WHITE_QUEENSIDE, BLACK_KINGSIDE, BLACK_QUEENSIDE};

    namespace bit {
        template <std::unsigned_integral T>
        constexpr int
        popcount(const T x) noexcept {
            return std::popcount(x);
        }

        template <std::unsigned_integral T>
        constexpr int
        get_lsb(const T bb) noexcept {
            return std::countr_zero(bb);
        }

        template <std::unsigned_integral T>
        constexpr int
        get_msb(const T bb) noexcept {
            return std::numeric_limits<T>::digits - 1 - std::countl_zero(bb);
        }

        template <std::unsigned_integral T>
        constexpr int
        pop_lsb(T& bb) noexcept {
            int n = std::countr_zero(bb);
            bb &= ~(static_cast<T>(1) << n);
            return n;
        }

        template <std::unsigned_integral T>
        constexpr int
        pop_msb(T& bb) noexcept {
            int n = std::numeric_limits<T>::digits - 1 - std::countl_zero(bb);
            bb &= ~(static_cast<T>(1) << n);
            return n;
        }

        template <typename T, std::enable_if_t<std::is_unsigned_v<T>, int> = 0>
        constexpr T
        shift_left(const T value, const unsigned shift) {
            return value << shift;
        }

        template <typename T, std::enable_if_t<std::is_unsigned_v<T>, int> = 0>
        constexpr T
        shift_right(const T value, const unsigned shift) {
            return value >> shift;
        }

    } // namespace bit

    // stored in bits 14-15 of a Move
    enum class MoveType : U16 { NORMAL = 0, PROMOTION = 1 << 14, EN_PASSANT = 2 << 14, CASTLING = 3 << 14 };
    using enum MoveType;

    // a move is encoded as an 16 bit unsigned int
    // 0-5 bit : to square (square 0 to 63)
    // 6-11 bit : from square (square 0 to 63)
    // 12-13 bit : promotion piece type (shifted by KNIGHT which is the lowest promotion to fit) or
    // castle type 14-15: promotion (1), en passant (2), castling (3)
    struct Move {
      public:
        Move() : m_data(0) {
        }
        constexpr explicit Move(const std::uint16_t d) noexcept : m_data(d) {
        }

        constexpr explicit Move(const Square from, const Square to) noexcept
            : m_data(static_cast<uint16_t>((idx(from) << 6) + idx(to))) {
        }

        // to build a move if you already know the type of move
        template <MoveType T>
        static constexpr Move
        make(const Square from, const Square to, const PieceType pt = KNIGHT) noexcept {
            static_assert(T != CASTLING);
            return Move{static_cast<uint16_t>(idx(T) + ((idx(pt) - idx(KNIGHT)) << 12) + (idx(from) << 6) + idx(to))};
        }

        template <MoveType T>
        static constexpr Move
        make(const Square from, const Square to, const CastlingType c) noexcept {
            static_assert(T == CASTLING);
            return Move(static_cast<uint16_t>(idx(T) + (idx(c) << 12) + (idx(from) << 6) + idx(to)));
        }

        [[nodiscard]] constexpr bool
        is_ok() const noexcept {
            return none().m_data != m_data && null().m_data != m_data;
        }

        // for these two moves from and to are the same
        static constexpr Move
        null() noexcept {
            return Move(65);
        }
        static constexpr Move
        none() noexcept {
            return Move(0);
        }

        constexpr bool
        operator==(const Move& m) const noexcept {
            return m_data == m.m_data;
        }
        constexpr bool
        operator!=(const Move& m) const noexcept {
            return m_data != m.m_data;
        }

        [[nodiscard]] constexpr std::uint16_t
        raw() const noexcept {
            return m_data;
        }

        [[nodiscard]] constexpr Square
        from_sq() const noexcept {
            assert(is_ok());
            return to_enum<Square>((m_data >> 6) & 0x3F);
        }

        [[nodiscard]] constexpr Square
        to_sq() const noexcept {
            assert(is_ok());
            return to_enum<Square>(m_data & 0x3F);
        }

        [[nodiscard]] constexpr MoveType
        type_of() const noexcept {
            return to_enum<MoveType>(m_data & (0b11 << 14));
        }

        [[nodiscard]] constexpr PieceType
        promotion_type() const noexcept {
            return to_enum<PieceType>((m_data >> 12 & 0b11) + idx(KNIGHT));
        }

        [[nodiscard]] constexpr CastlingType
        castling_type() const noexcept {
            return to_enum<CastlingType>(m_data >> 12 & 0b11);
        }

        std::uint16_t m_data;
    };
} // namespace chepp

template <>
struct std::hash<chepp::Move> {
    std::size_t
    operator()(const chepp::Move& m) const noexcept {
        return std::hash<std::uint16_t>()(m.raw());
    }
};

namespace chepp {
    [[nodiscard]] constexpr CastlingRights
    CastlingRights::lost_from_move(const Move move) const {
        return CastlingRights{
            (CASTLING_LOST_TABLE[idx(move.from_sq())].m_mask | CASTLING_LOST_TABLE[idx(move.to_sq())].m_mask) &
            m_mask};
    }

    struct Fen {
        std::array<Piece, N_SQUARES> pieces = filled<Piece, N_SQUARES>(NO_PIECE);
        Color                        color{WHITE};
        CastlingRights               crs{};
        Square                       ep_square{NO_SQUARE};
        uint16_t                     halfmove{0}, fullmove{1};
    };
} // namespace chepp

namespace chepp {

    inline constexpr int MAX_PLY = 255;

    inline constexpr int MATE_SCORE    = 32000;
    inline constexpr int INF_SCORE     = 32001;
    inline constexpr int INVALID_SCORE = 32002;

    inline constexpr int MAX_MOVES = 256;

    inline constexpr int WIN_TB           = 10000;
    inline constexpr int LOSS_TB          = -WIN_TB;
    inline constexpr int MATE             = 32000;
    inline constexpr int MATED            = -MATE;
    inline constexpr int MATE_IN_MAX_PLY  = MATE - MAX_PLY;
    inline constexpr int MATED_IN_MAX_PLY = -MATE_IN_MAX_PLY;
    inline constexpr int INF              = 32001;
    inline constexpr int INVALID          = 32002;

    constexpr int
    mate_in(const int ply) noexcept {
        // better to mate quick -> ply is small
        return MATE - ply;
    }

    constexpr int
    mated_in(const int ply) noexcept {
        // better if mate slow -> ply big
        return MATED + ply;
    }

    constexpr int
    absolute_eval(const int eval, const Color side) noexcept {
        return side == WHITE ? eval : -eval;
    }

    constexpr int
    relative_eval(const int eval, const Color side) noexcept {
        return side == WHITE ? eval : -eval;
    }

    inline constexpr auto start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    using MoveList = ArrayList<Move, MAX_MOVES>;

    using MoveScoreT = int;

    struct ScoredMove {
        Move       move{};
        MoveScoreT score{};
    };

    struct ScoredMoveList : ArrayList<ScoredMove, MoveList::capacity()> {
        using Base = ArrayList<ScoredMove, MoveList::capacity()>;
        using Base::push_back;
        using Base::operator[];
        using Base::begin;
        using Base::end;
        using Base::size;

        ScoredMoveList() = default;

        template <typename ScoringFn, ranges::range Range>
            requires std::is_invocable_r_v<MoveScoreT, ScoringFn, Move>
        ScoredMoveList(Range&& move_list, ScoringFn&& scoring_fn) {
            for (auto&& move : move_list) {
                push_back({move, scoring_fn(move)});
            }
        }
    };

    template <typename Container>
    struct RandomAccessHandle {
        using container_type = std::remove_reference_t<Container>;
        using value_type     = typename container_type::value_type;

        container_type* ptr;
        uint32_t        index;

        HEDLEY_ALWAYS_INLINE
        RandomAccessHandle(container_type* p, uint32_t i)
            : ptr(p), index(i) {}

        HEDLEY_ALWAYS_INLINE
        RandomAccessHandle()
            : ptr(nullptr), index(0) {}

        HEDLEY_ALWAYS_INLINE value_type&
        operator*() const {
            return (*ptr)[index];
        }

        HEDLEY_ALWAYS_INLINE value_type*
        operator->() const {
            return &(*ptr)[index];
        }

        HEDLEY_ALWAYS_INLINE value_type&
        operator()() const {
            return **this;
        }

        [[nodiscard]] HEDLEY_ALWAYS_INLINE bool
        is_valid() const {
            return ptr != nullptr && index < ptr->size();
        }

        HEDLEY_ALWAYS_INLINE bool
        operator==(const RandomAccessHandle& other) const {
            return ptr == other.ptr && index == other.index;
        }

        HEDLEY_ALWAYS_INLINE bool
        operator!=(const RandomAccessHandle& other) const {
            return !(*this == other);
        }
    };
    template <typename Pred1, typename Pred2>
    auto
    or_predicate(Pred1 a, Pred2 b) {
        return [=](auto&& x) { return a(x) || b(x); };
    }

    template <std::size_t N, typename F, std::size_t... I>
    constexpr auto
    create_array_impl(F&& func, std::index_sequence<I...>) {
        return std::array<std::invoke_result_t<F, std::size_t>, N>{{func(I)...}};
    }

    template <std::size_t N, typename F>
    constexpr auto
    create_array(F&& func) {
        return create_array_impl<N>(std::forward<F>(func), std::make_index_sequence<N>{});
    }
} // namespace chepp
#endif
