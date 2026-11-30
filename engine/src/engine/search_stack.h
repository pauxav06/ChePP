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

        // The network, its accumulators brought up to the current ply. Moves only record that an
        // update is due; it is applied here, so nodes that never evaluate never pay for it.
        [[nodiscard]] nnue::Network&
        network() {
            for (int p = m_synced + 1; p <= ply(); ++p) {
                if (m_updates_network[p]) m_network->update(m_positions[p - 1], m_positions[p]);
            }
            m_synced = ply();
            return *m_network;
        }

        [[nodiscard]] Histories&
        histories() {
            return m_histories;
        }

        // the node one ply deeper, still holding what its last search left there
        [[nodiscard]] const Node&
        child() const {
            assert(ply() + 1 < MAX_PLY);
            return m_nodes[ply() + 1];
        }


        void
        do_move(const Move move) {
            m_positions.do_move(move);
            m_updates_network[ply()] = move != Move::none() && move != Move::null();
            update_last_node();
        }

        void
        undo_move() {
            assert(ply() > 0);
            reset_last_node();
            if (m_synced == ply()) {
                if (m_updates_network[ply()]) m_network->undo();
                m_synced = ply() - 1;
            }
            m_positions.undo_move();
        }

      private:
        void
        update_last_node() {
            Node& node = m_nodes[ply()];
            node.prev  = ply() == 0 ? nullptr : &m_nodes[ply() - 1];
            node.ply   = ply();
            node.position      = m_positions.handle_to_last();
            node.is_repetition = m_positions.is_repetition();

            node.single_extensions = node.prev != nullptr ? m_nodes[ply() - 1].single_extensions : 0;
            node.double_extensions = node.prev != nullptr ? m_nodes[ply() - 1].double_extensions : 0;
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
            node.is_repetition      = false;
            node.double_extensions  = 0;
            node.single_extensions  = 0;
        }

        Positions                            m_positions;
        std::shared_ptr<nnue::Network> m_network;
        std::array<bool, MAX_PLY>      m_updates_network{}; // whether the move into a ply changes the accumulators
        int                            m_synced{0};         // plies whose accumulators the network holds
        std::unique_ptr<Node[]>              m_nodes;

        Histories&                           m_histories;
    };
} // namespace chepp

#endif // CHEPP_SEARCH_STACK_H
