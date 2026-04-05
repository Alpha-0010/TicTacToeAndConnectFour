"""
Self-play training opponent.

Wraps any agent (DQNAgent or QLearningAgent) and exposes a
`select_action(game, player)` interface compatible with the training loops.

A frozen deep-copy of the agent is refreshed every `update_every` calls.
Training the agent against a lagged copy of itself prevents the moving-target
instability that would arise if both copies updated simultaneously, while still
ensuring the opponent improves alongside the agent over time.
"""
import copy


class SelfPlayOpponent:
    """
    Periodically-frozen snapshot of a live agent used as a self-play opponent.

    Parameters
    ----------
    agent :        The live training agent (DQNAgent or QLearningAgent).
    update_every : Refresh the frozen copy every this many `select_action` calls.
    frozen_epsilon: Exploration rate of the frozen copy (a small value like 0.05
                   adds diversity; set 0.0 for fully greedy frozen opponent).
    """

    def __init__(self, agent, update_every: int = 1_000, frozen_epsilon: float = 0.05):
        self.agent = agent
        self.update_every = update_every
        self.frozen_epsilon = frozen_epsilon
        self._call_count = 0
        self._frozen = None
        self._refresh()

    def _refresh(self) -> None:
        """Snapshot current agent weights into the frozen copy."""
        self._frozen = copy.deepcopy(self.agent)
        self._frozen.epsilon = self.frozen_epsilon

    def select_action(self, game, player: int) -> int:
        self._call_count += 1
        if self._call_count % self.update_every == 0:
            self._refresh()
        return self._frozen.select_action(game, player, training=False)

    def __repr__(self) -> str:
        return (
            f"SelfPlayOpponent(update_every={self.update_every}, "
            f"ε_frozen={self.frozen_epsilon})"
        )
