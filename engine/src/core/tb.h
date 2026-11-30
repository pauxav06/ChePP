#ifndef TB_H
#define TB_H

#include "error.h"
#include "types.h"

#include <optional>
#include <string_view>

namespace chepp {
    class Position;

    // Loads the Syzygy tables found in `path` (directories separated as fathom expects).
    [[nodiscard]] Result<void> init_tb(std::string_view path);

    // Largest piece count covered by the loaded tablebases, 0 if none are loaded.
    [[nodiscard]] unsigned tb_max_pieces();

    // win / loss within the 50-move rule; cursed win and blessed loss are draws under it
    enum class TbWdl { Loss, BlessedLoss, Draw, CursedWin, Win };

    // nullopt when not covered (too many pieces, castling rights, halfmove clock != 0)
    [[nodiscard]] std::optional<TbWdl> probe_wdl(const Position& pos);

    struct TbRootMove {
        Move     move;
        TbWdl    wdl;
        unsigned dtz;
    };

    // DTZ-best move, nullopt when not covered
    [[nodiscard]] std::optional<TbRootMove> probe_root(const Position& pos);
} // namespace chepp

#endif // TB_H
