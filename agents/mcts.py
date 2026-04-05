"""
Monte Carlo Tree Search (MCTS) agent with UCT selection policy.
"""
import math
import random
import time
from typing import Dict, List, Optional


# ============================================================================
# Internal tree node
# ============================================================================

class _MCTSNode:

    __slots__ = ("game", "parent", "action", "children", "untried_actions", "N", "W")

    def __init__(
        self,
        game,
        parent: Optional["_MCTSNode"] = None,
        action: Optional[int] = None,
    ) -> None:
        self.game = game
        self.parent = parent
        self.action = action

        self.children: Dict[int, "_MCTSNode"] = {}

        # Shuffled so expansion order is random (avoids systematic bias)
        self.untried_actions: List[int] = (
            list(game.get_valid_moves()) if not game.done else []
        )
        random.shuffle(self.untried_actions)

        self.N: int = 0
        self.W: float = 0.0

    # ------------------------------------------------------------------

    @property
    def Q(self) -> float:
        """Mean value from agent_player's perspective."""
        return self.W / self.N if self.N > 0 else 0.0

    def is_terminal(self) -> bool:
        return self.game.done

    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0

    def ucb_score(self, agent_player: int, c: float) -> float:
        """
        UCB1 score used by the parent to select this node.
        """
        if self.N == 0:
            return math.inf

        # parent.game.current_player is the player making the decision at parent
        if self.parent.game.current_player == agent_player:
            exploitation = self.Q
        else:
            exploitation = 1.0 - self.Q

        exploration = c * math.sqrt(math.log(self.parent.N) / self.N)
        return exploitation + exploration


# ============================================================================
# MCTS Agent
# ============================================================================

class MCTSAgent:

    def __init__(
        self,
        n_simulations: int = 500,
        c_puct: float = math.sqrt(2),
        timeout_seconds: Optional[float] = None,
        rollout_depth: Optional[int] = None,
    ) -> None:
        self.n_simulations = n_simulations
        self.c_puct = c_puct
        self.timeout_seconds = timeout_seconds
        self.rollout_depth = rollout_depth

        # Public diagnostics — inspect after select_action()
        self.last_simulations_run: int = 0
        self.last_move_time: float = 0.0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def select_action(self, game, player: int) -> int:
        """
        Run MCTS and return the most-visited action from the root.
        """
        start_time = time.time()
        root = _MCTSNode(game.clone())

        sims_run = 0
        for _ in range(self.n_simulations):
            if (
                self.timeout_seconds is not None
                and (time.time() - start_time) > self.timeout_seconds
            ):
                break

            # ---- 1. Selection ----------------------------------------
            node = self._select(root, player)

            # ---- 2. Expansion ----------------------------------------
            if not node.is_terminal():
                node = self._expand(node)

            # ---- 3. Simulation (rollout) ------------------------------
            value = self._rollout(node, player)

            # ---- 4. Backpropagation ----------------------------------
            self._backpropagate(node, value)
            sims_run += 1

        self.last_simulations_run = sims_run
        self.last_move_time = time.time() - start_time

        if not root.children:
            # Fallback: timeout triggered before first expansion
            return random.choice(game.get_valid_moves())

        # Return the action leading to the most-visited child
        return max(root.children, key=lambda a: root.children[a].N)

    # ------------------------------------------------------------------
    # MCTS phases
    # ------------------------------------------------------------------

    def _select(self, node: _MCTSNode, player: int) -> _MCTSNode:
        """
        Traverse the tree from `node` using UCB1 until an unexpanded
        or terminal node is reached.
        """
        while not node.is_terminal() and node.is_fully_expanded():
            node = max(
                node.children.values(),
                key=lambda child: child.ucb_score(player, self.c_puct),
            )
        return node

    def _expand(self, node: _MCTSNode) -> _MCTSNode:
        """
        Pop one action from `node.untried_actions`, create the
        corresponding child node, register it, and return it.
        """
        action = node.untried_actions.pop()
        child_game = node.game.clone()
        child_game.make_move(action)
        child = _MCTSNode(child_game, parent=node, action=action)
        node.children[action] = child
        return child

    def _rollout(self, node: _MCTSNode, player: int) -> float:
        """
        Random simulation from `node` to a terminal state (or depth limit).
        """
        game = node.game.clone()
        depth = 0

        while not game.done:
            if self.rollout_depth is not None and depth >= self.rollout_depth:
                # Normalise heuristic: max plausible magnitude ≈ 100
                h = game.heuristic_score(player)
                return max(0.0, min(1.0, 0.5 + h / 200.0))
            game.make_move(random.choice(game.get_valid_moves()))
            depth += 1

        if game.winner == player:
            return 1.0
        elif game.winner == 0:
            return 0.5
        return 0.0

    def _backpropagate(self, node: _MCTSNode, value: float) -> None:

        current: Optional[_MCTSNode] = node
        while current is not None:
            current.N += 1
            current.W += value
            current = current.parent

   

    def __repr__(self) -> str:
        parts = [f"sims={self.n_simulations}", f"c={self.c_puct:.3f}"]
        if self.timeout_seconds is not None:
            parts.append(f"timeout={self.timeout_seconds}s")
        if self.rollout_depth is not None:
            parts.append(f"rollout_depth={self.rollout_depth}")
        return f"MCTSAgent({', '.join(parts)})"
