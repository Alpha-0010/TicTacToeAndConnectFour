"""
Default opponent and random agent.

DefaultOpponent strategy (in strict priority order):
  1. Take any immediately winning move.
  2. Block any immediately winning move of the opponent.
  3. Fall back to a random legal move.

This is strictly stronger than pure-random play and serves as the
baseline opponent required by the assignment specification.
"""
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from games.tictactoe import TicTacToe
    from games.connect4 import Connect4


class DefaultOpponent:
    """Rule-based semi-intelligent opponent: win > block > random."""

    def select_action(self, game, player: int) -> int:
        valid_moves = game.get_valid_moves()
        opponent = 3 - player

        # Priority 1: win immediately if possible
        for action in valid_moves:
            if self._would_win(game, action, player):
                return action

        # Priority 2: block the opponent's immediate win
        for action in valid_moves:
            if self._would_win(game, action, opponent):
                return action

        # Priority 3: random fallback
        return random.choice(valid_moves)

    @staticmethod
    def _would_win(game, action: int, player: int) -> bool:
        """Check whether `player` wins by making `action` in the current game state."""
        # Temporarily hijack a clone's current_player to check the outcome
        clone = game.clone()
        clone.current_player = player
        clone.make_move(action)
        return clone.winner == player

    def __repr__(self) -> str:
        return "DefaultOpponent(win > block > random)"


class RandomAgent:
    """Uniformly random agent — useful as a training opponent for RL."""

    def select_action(self, game, player: int) -> int:
        return random.choice(game.get_valid_moves())

    def __repr__(self) -> str:
        return "RandomAgent(uniform random)"
