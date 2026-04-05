"""
Tabular Q-learning agent.

State representation: board from the current agent's perspective,
normalized so own pieces = 1, opponent pieces = -1, empty = 0.
This perspective-invariant encoding allows the same Q-table to be
used regardless of whether the agent is player 1 or player 2.

Q-table: Python defaultdict mapping state_key (tuple) -> np.ndarray
of shape (n_actions,). Only states that have been visited are stored,
making memory usage proportional to experience rather than state-space size.

Scalability analysis and known limitations
------------------------------------------
Tabular Q-learning converges to the true Q* only when every (state, action)
pair is visited infinitely often (GLIE conditions, Watkins & Dayan 1992).
This is feasible for small games:

  TicTacToe:  ~5,478 unique reachable states × 9 actions ≈ 49 k entries.
              Tractable; the agent reliably converges within 100 k episodes.

  Connect4:   Reachable states ≈ 4.5 × 10^12 (Tromp 2008).  Even with
              500 k episodes × ~20 moves ≈ 10 M transitions, Q-table
              coverage is < 0.001 % of the state space.  The agent cannot
              converge and plays near-randomly.

This is EXPECTED and documented behaviour.  The tabular agent is included
for completeness and as a baseline; it is not competitive on Connect4.
The correct approach for large-state games is function approximation —
DQN is implemented separately in agents/dqn.py and uses the full
Double-Dueling-PER stack with an optional CNN backbone.

If stronger tabular-style learning on Connect4 is desired, the natural
extension is linear function approximation:
  Q(s, a) ≈ w^T φ(s, a)
where φ(s, a) is the feature vector returned by the Connect4 heuristic
evaluated after action a.  This is left as a known future improvement.
"""
import os
import pickle
import random
from collections import defaultdict
from typing import List, Optional

import numpy as np


class QLearningAgent:
    """
    Tabular Q-learning agent for board games.

    Update rule:
        Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_{a'} Q(s', a') - Q(s, a)]
    where the max is taken only over legal next actions.
    """

    def __init__(
        self,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9995,
    ):
        """
        Args:
            n_actions:      Number of possible actions (9 for TTT, 7 for C4).
            alpha:          Learning rate.
            gamma:          Discount factor.
            epsilon:        Initial exploration rate (1.0 = fully random).
            epsilon_min:    Floor on exploration rate.
            epsilon_decay:  Multiplicative decay applied after every Q-update.
        """
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.q_table: defaultdict = defaultdict(lambda: np.zeros(n_actions, dtype=np.float32))

        self.training_steps: int = 0
        self.episodes_trained: int = 0

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(
        self,
        game,
        player: int,
        training: bool = False,
    ) -> int:
        """
        Epsilon-greedy action selection.

        Args:
            game:     Current game state.
            player:   This agent's player ID.
            training: If True, apply epsilon-greedy exploration; else greedy.

        Returns:
            Selected legal action.
        """
        valid_moves = game.get_valid_moves()

        if training and random.random() < self.epsilon:
            return random.choice(valid_moves)

        state_key = game.get_state_key(perspective_player=player)
        q_vals = self.q_table[state_key]

        # Mask illegal actions so argmax is always over valid moves only
        masked = np.full(self.n_actions, -np.inf, dtype=np.float32)
        for m in valid_moves:
            masked[m] = q_vals[m]

        return int(np.argmax(masked))

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def update(
        self,
        state_key: tuple,
        action: int,
        reward: float,
        next_state_key: tuple,
        done: bool,
        valid_next_moves: List[int],
    ) -> None:
        """
        Perform one Q-learning update step.

        Args:
            state_key:       Perspective-normalized state before action.
            action:          Action taken.
            reward:          Observed reward (+1 win, -1 loss, 0 otherwise).
            next_state_key:  Perspective-normalized state after both agent and
                             opponent have moved.
            done:            Whether the episode ended.
            valid_next_moves: Legal moves from next_state (needed for masked max).
        """
        current_q = self.q_table[state_key][action]

        if done:
            target = reward
        else:
            next_q = self.q_table[next_state_key]
            if valid_next_moves:
                max_next_q = float(max(next_q[m] for m in valid_next_moves))
            else:
                max_next_q = 0.0
            target = reward + self.gamma * max_next_q

        self.q_table[state_key][action] += self.alpha * (target - current_q)

        # Decay exploration rate
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        self.training_steps += 1

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Persist Q-table and training metadata to disk."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "q_table": dict(self.q_table),
                    "epsilon": self.epsilon,
                    "training_steps": self.training_steps,
                    "episodes_trained": self.episodes_trained,
                    "n_actions": self.n_actions,
                },
                f,
            )

    def load(self, path: str) -> None:
        """Load Q-table and training metadata from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        n = data.get("n_actions", self.n_actions)
        self.q_table = defaultdict(
            lambda: np.zeros(n, dtype=np.float32),
            {k: v for k, v in data["q_table"].items()},
        )
        self.epsilon = data.get("epsilon", self.epsilon_min)
        self.training_steps = data.get("training_steps", 0)
        self.episodes_trained = data.get("episodes_trained", 0)

    def state_space_coverage(self) -> str:
        """
        Return a human-readable summary of Q-table coverage.

        For TicTacToe (~5k reachable states) coverage quickly approaches
        100%.  For Connect4 (~4.5 T states) coverage will always be
        negligibly small — this is the fundamental limitation of tabular RL.
        """
        n = len(self.q_table)
        ttt_total = 5_478
        c4_total  = 4_531_985_219_092   # Tromp (2008) exact count
        ttt_pct   = min(100.0, 100.0 * n / ttt_total)
        c4_pct    = 100.0 * n / c4_total
        return (
            f"Q-table: {n:,} states visited  "
            f"(TTT coverage {ttt_pct:.1f}%,  "
            f"C4 coverage {c4_pct:.2e}%)"
        )

    def __repr__(self) -> str:
        return (
            f"QLearningAgent(states={len(self.q_table)}, "
            f"epsilon={self.epsilon:.4f}, steps={self.training_steps})"
        )
