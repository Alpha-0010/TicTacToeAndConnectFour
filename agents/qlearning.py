"""
Tabular Q-learning agent.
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
