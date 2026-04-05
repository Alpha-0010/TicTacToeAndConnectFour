"""
Self-play training opponent.
"""
import copy


class SelfPlayOpponent:
    """
    Periodically-frozen snapshot of a live agent used as a self-play opponent.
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
