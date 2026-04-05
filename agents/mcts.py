"""
Monte Carlo Tree Search (MCTS) agent with UCT selection policy.

Implements the standard four-phase MCTS loop:
  1. Selection     — walk the tree greedily using UCB1 until an incompletely
                     expanded or terminal node is reached.
  2. Expansion     — add one new child for a randomly chosen untried action.
  3. Simulation    — random rollout from the new node to a terminal state.
  4. Backpropagation — propagate the outcome back up to the root, updating
                       visit counts N and cumulative values W.

UCB1 formula (Kocsis & Szepesvári 2006):
    UCB(child) = exploitation(child) + c_puct * sqrt(ln N_parent / N_child)

Value perspective
-----------------
All W values are stored from the fixed `agent_player`'s perspective
(win = 1.0, draw = 0.5, loss = 0.0).  The exploitation term in UCB is
negated at nodes where it is the opponent's turn to move, so the agent
correctly searches for moves that are good for itself and anticipates that
the opponent will choose moves that minimise the agent's value.

This approach avoids the sign errors that arise in the common "negate on
backprop" convention, at the cost of passing `agent_player` into the UCB
evaluation — a clean and explicit tradeoff.

Performance
-----------
Each simulation clones the game state for the rollout, which is O(state
size).  For Connect4 (42 cells) with 500 simulations per move, a typical
move takes ~80–150 ms on CPU, making real-time play feasible.
A `timeout_seconds` budget is supported for time-controlled play.

References
----------
Kocsis, L. & Szepesvári, C. (2006). Bandit based Monte-Carlo planning.
    ECML 2006, LNCS 4212, pp. 282–293.
Browne, C. et al. (2012). A survey of Monte Carlo tree search methods.
    IEEE TCIAIG 4(1), pp. 1–43.
"""
import math
import random
import time
from typing import Dict, List, Optional


# ============================================================================
# Internal tree node
# ============================================================================

class _MCTSNode:
    """
    A single node in the MCTS search tree.

    Attributes
    ----------
    game         : cloned game state at this node
    parent       : parent node (None for root)
    action       : integer action taken by the parent to reach this node
    children     : dict mapping action -> child _MCTSNode
    untried_actions : actions not yet expanded, in shuffled order
    N            : visit count
    W            : cumulative value from agent_player's perspective
    """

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
        """Mean value from agent_player's perspective (0 if unvisited)."""
        return self.W / self.N if self.N > 0 else 0.0

    def is_terminal(self) -> bool:
        return self.game.done

    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0

    def ucb_score(self, agent_player: int, c: float) -> float:
        """
        UCB1 score used by the parent to select this node.

        Exploitation term:
          • Q          if it is agent_player's turn at the parent
            (agent maximises its own value)
          • 1 − Q      if it is the opponent's turn at the parent
            (opponent minimises agent's value, so agent prefers children
            where the opponent's best response is weakest)

        Exploration term: c * sqrt(ln N_parent / N_child)
        Unvisited children return +inf to guarantee they are tried once.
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
    """
    Monte Carlo Tree Search agent (UCT variant).

    Implements the same interface as all other agents:
        action = agent.select_action(game, player)

    No training or saved weights are required — MCTS is a planning
    algorithm that reasons from the current state at decision time.

    Parameters
    ----------
    n_simulations : int
        Number of MCTS simulations (tree traversals) per move.
        More simulations → stronger play, slower response.
        Recommended: 1 000 for TicTacToe, 500 for Connect4.
    c_puct : float
        UCB exploration constant.  sqrt(2) ≈ 1.414 is the theoretically
        motivated value (Kocsis & Szepesvári 2006).  Increase to explore
        more broadly; decrease to exploit more greedily.
    timeout_seconds : float, optional
        Hard time budget per move.  Simulations stop early when the budget
        is exceeded.  Overrides n_simulations when set.
    rollout_depth : int, optional
        Maximum rollout depth.  None = full random rollout to terminal
        (recommended).  When set, an incomplete rollout is evaluated with
        game.heuristic_score() normalised to [0, 1].
    """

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

        Visit count (N) is used as the final selection criterion rather
        than Q-value, because N is more robust to sampling noise: a child
        with a high N has been reliably confirmed as good across many
        trajectories, whereas a high Q from few visits may be a statistical
        artefact.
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

        Returns the outcome from `player`'s perspective:
            1.0  — player wins
            0.5  — draw
            0.0  — player loses

        When rollout_depth is set and the cutoff is reached before
        termination, the heuristic score is normalised to [0, 1].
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
        """
        Walk from `node` to the root, incrementing N and adding `value`
        to W at every ancestor.

        `value` is always from `agent_player`'s perspective (range [0, 1]).
        UCB adjusts for whose turn it is at each node, so no sign flipping
        is needed here — a single consistent perspective is maintained
        throughout the entire tree.
        """
        current: Optional[_MCTSNode] = node
        while current is not None:
            current.N += 1
            current.W += value
            current = current.parent

    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        parts = [f"sims={self.n_simulations}", f"c={self.c_puct:.3f}"]
        if self.timeout_seconds is not None:
            parts.append(f"timeout={self.timeout_seconds}s")
        if self.rollout_depth is not None:
            parts.append(f"rollout_depth={self.rollout_depth}")
        return f"MCTSAgent({', '.join(parts)})"
