//
// Created by paul on 9/13/25.
//

#ifndef CHEPP_SEARCH_STACK_H
#define CHEPP_SEARCH_STACK_H

#include "core.h"
#include "history.h"
#include "network.h"

#include <cassert>
#include <memory>

namespace chepp {
    class SearchStack {
      public:
        // null pointers indicate the desired information does not exist and should be checked
        struct Node {
            Node* prev{};
            int   ply{};

            Positions::Handle    position{};
            nnue::Network* network{};

            bool is_repetition{false};
            int  static_eval{0}; // corrected, 0 when in check
            bool in_check{false};
            int  raw_eval{0};

            Move excluded{Move::none()};
            int  single_extensions{0};
            int  double_extensions{0};

            Move best_move{Move::none()};

            // principal variation from this node, filled at PV nodes
            std::array<Move, MAX_PLY> pv{};
            int                       pv_len{0};

            Move               killer1{Move::none()};
            Move               killer2{Move::none()};
            History*           continuation_history{};
            History*           history{};
            CaptureHistory*    capture_history{};
        };

        explicit SearchStack(const Positions&                      positions,
                             const std::shared_ptr<nnue::Network>& network,
                             Histories&                            histories)
            : m_positions(positions), m_network(network), m_nodes(std::make_unique<Node[]>(MAX_PLY)),
              m_histories(histories) {
            m_network->init(m_positions.last());
            update_last_node();
        }

        [[nodiscard]] int
        ply() const {
            return m_positions.ply();
        }

        Node&
        operator[](const int i) {
            assert(i >= 0 && i <= ply());
            return m_nodes[i];
        }

        const Node&
        operator[](const int i) const {
            assert(i >= 0 && i <= ply());
            return m_nodes[i];
        }

        // the node one ply deeper, still holding what its last search left there
        [[nodiscard]] const Node&
        child() const {
            assert(ply() + 1 < MAX_PLY);
            return m_nodes[ply() + 1];
        }

        // a node `plies` deeper than the current one, nullptr past the end of the stack
        [[nodiscard]] Node*
        below(const int plies) {
            return ply() + plies < MAX_PLY ? &m_nodes[ply() + plies] : nullptr;
        }

        void
        do_move(const Move move, const bool update_nnue) {
            const int init_ply = ply();
            m_positions.do_move(move);
            if (update_nnue && move != Move::none() && move != Move::null()) {
                m_network->update(m_positions[init_ply], m_positions[ply()]);
            }
            update_last_node();
        }

        void
        undo_move(const bool update_nnue) {
            assert(ply() > 0);
            const Move move = m_positions.last().move();
            reset_last_node();
            if (update_nnue && move != Move::none() && move != Move::null()) {
                m_network->undo();
            }
            m_positions.undo_move();
        }

      private:
        void
        update_last_node() {
            Node& node = m_nodes[ply()];
            node.prev  = ply() == 0 ? nullptr : &m_nodes[ply() - 1];
            node.ply   = ply();

            node.network       = m_network.get();
            node.position      = m_positions.handle_to_last();
            node.is_repetition = m_positions.is_repetition();

            node.single_extensions = node.prev != nullptr ? m_nodes[ply() - 1].single_extensions : 0;
            node.double_extensions = node.prev != nullptr ? m_nodes[ply() - 1].double_extensions : 0;

            node.history              = &m_histories.quiet;
            node.capture_history      = &m_histories.capture;
            node.continuation_history = node.prev == nullptr ? nullptr
                                        : node.position->move() == Move::null()
                                            ? nullptr
                                            : &m_histories.continuation.get_relevant_history(node.position());
        }

        void
        reset_last_node() {
            Node& node              = m_nodes[ply()];
            node.prev               = nullptr;
            node.ply                = 0;
            node.position           = Positions::Handle{nullptr, 0};
            node.network            = nullptr;
            node.history            = nullptr;
            node.capture_history    = nullptr;
            node.is_repetition      = false;
            node.double_extensions  = 0;
            node.single_extensions  = 0;
        }

        Positions                            m_positions;
        std::shared_ptr<nnue::Network> m_network;
        std::unique_ptr<Node[]>              m_nodes;

        Histories&                           m_histories;
    };
} // namespace chepp

#endif // CHEPP_SEARCH_STACK_H
