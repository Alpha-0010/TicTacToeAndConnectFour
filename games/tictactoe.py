"""
Tic Tac Toe (3x3) game environment.

Players: 1 (X) and 2 (O). Empty cells = 0.
Board: 1D numpy array of length 9, row-major.
Actions: integers 0-8 representing cell positions:
    0 | 1 | 2
    ---------
    3 | 4 | 5
    ---------
    6 | 7 | 8
"""
import numpy as np
from typing import List, Optional, Tuple


class TicTacToe:
    ROWS = 3
    COLS = 3
    N_ACTIONS = 9
    STATE_SIZE = 9

    WIN_COMBOS: List[Tuple[int, int, int]] = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),   # rows
        (0, 3, 6), (1, 4, 7), (2, 5, 8),   # cols
        (0, 4, 8), (2, 4, 6),               # diagonals
    ]

    def __init__(self):
        self.board: np.ndarray = np.zeros(9, dtype=np.int8)
        self.current_player: int = 1
        self.done: bool = False
        self.winner: Optional[int] = None   # None=ongoing, 1/2=winner, 0=draw
        self.move_count: int = 0
        # Move stack for undo support (used by minimax)
        self._move_stack: List[int] = []

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self.board[:] = 0
        self.current_player = 1
        self.done = False
        self.winner = None
        self.move_count = 0
        self._move_stack.clear()

    def get_valid_moves(self) -> List[int]:
        return [int(i) for i in np.where(self.board == 0)[0]]

    def is_valid_move(self, action: int) -> bool:
        return 0 <= action < 9 and self.board[action] == 0

    def make_move(self, action: int) -> None:
        """Apply action for current_player (mutates state)."""
        if self.done:
            raise ValueError("Game is already finished.")
        if not self.is_valid_move(action):
            raise ValueError(f"Invalid action {action}: cell occupied or out of range.")
        self.board[action] = self.current_player
        self.move_count += 1
        self._move_stack.append(action)
        self._check_terminal()
        if not self.done:
            self.current_player = 3 - self.current_player

    def undo_move(self) -> None:
        """Undo the last move (used by minimax tree search)."""
        if not self._move_stack:
            raise ValueError("No moves to undo.")
        action = self._move_stack.pop()
        # Determine who played that move (current_player was switched after the move,
        # but if game ended done=True current_player was NOT switched)
        if self.done:
            who_played = self.current_player   # not switched when done
        else:
            who_played = 3 - self.current_player  # was switched, so reverse
        self.board[action] = 0
        self.move_count -= 1
        self.done = False
        self.winner = None
        self.current_player = who_played

    # ------------------------------------------------------------------
    # State encoding
    # ------------------------------------------------------------------

    def get_state_key(self, perspective_player: Optional[int] = None) -> tuple:
        """
        Hashable state for tabular Q-learning.
        If perspective_player given: own=1, opp=-1, empty=0.
        """
        if perspective_player is None:
            return tuple(self.board)
        return tuple(
            1 if c == perspective_player else (-1 if c != 0 else 0)
            for c in self.board
        )

    def get_state_array(self, perspective_player: int) -> np.ndarray:
        """Float32 array for DQN: own=+1, opp=-1, empty=0."""
        state = np.zeros(9, dtype=np.float32)
        for i, c in enumerate(self.board):
            if c == perspective_player:
                state[i] = 1.0
            elif c != 0:
                state[i] = -1.0
        return state

    def heuristic_score(self, player: int) -> float:
        """TicTacToe is always searched to terminal depth; heuristic not used."""
        return 0.0

    # ------------------------------------------------------------------
    # Terminal check
    # ------------------------------------------------------------------

    def _check_terminal(self) -> None:
        p = self.current_player
        b = self.board
        for a, bb, c in self.WIN_COMBOS:
            if b[a] == p and b[bb] == p and b[c] == p:
                self.done = True
                self.winner = p
                return
        if self.move_count == 9:
            self.done = True
            self.winner = 0

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def clone(self) -> "TicTacToe":
        g = TicTacToe.__new__(TicTacToe)
        g.board = self.board.copy()
        g.current_player = self.current_player
        g.done = self.done
        g.winner = self.winner
        g.move_count = self.move_count
        g._move_stack = self._move_stack.copy()
        return g

    def render(self) -> str:
        sym = {0: ".", 1: "X", 2: "O"}
        rows = [" | ".join(sym[self.board[i * 3 + j]] for j in range(3)) for i in range(3)]
        return "\n---------\n".join(rows)

    def print_board(self) -> None:
        print("\n" + self.render() + "\n")

    def __repr__(self) -> str:
        return f"TicTacToe(player={self.current_player}, moves={self.move_count}, done={self.done})"
