"""
Connect 4 (6x7) game environment.

Players: 1 and 2. Empty = 0.
Board: 2D numpy array shape (ROWS, COLS), row 0 = top, row 5 = bottom.
Actions: column index 0-6. Pieces fall to the lowest empty row.

Implements O(1) undo_move via per-column row stacks, which is critical
for minimax performance.
"""
import numpy as np
from typing import List, Optional, Tuple


def _evaluate_window(w0: int, w1: int, w2: int, w3: int, player: int, opponent: int) -> float:
    """
    Score a length-4 window for the Connect4 heuristic.

    Improvements over the original:
    - Symmetric opponent penalty: opp 3-in-a-row scores -5 (was -4) to match
      the +5 awarded for own 3-in-a-row.
    - Slightly higher open-two score (2.5) to reflect higher potential.
    Uses pure Python for speed — numpy overhead on size-4 arrays is substantial.
    """
    pc = (w0 == player)   + (w1 == player)   + (w2 == player)   + (w3 == player)
    oc = (w0 == opponent) + (w1 == opponent) + (w2 == opponent) + (w3 == opponent)

    # Contested window — neither player can complete it
    if pc > 0 and oc > 0:
        return 0.0

    ec = 4 - pc - oc

    if pc == 4:             return 1000.0
    if pc == 3 and ec == 1: return 5.0
    if pc == 2 and ec == 2: return 2.5    # was 2.0
    if oc == 3 and ec == 1: return -5.0   # was -4.0 (now symmetric with +5)
    if oc == 2 and ec == 2: return -2.5   # was -1.0 (now symmetric with +2.5)
    return 0.0


class Connect4:
    ROWS = 6
    COLS = 7
    N_ACTIONS = 7
    STATE_SIZE = 42  # ROWS * COLS

    def __init__(self):
        # Board[0] = top row, Board[5] = bottom row
        self.board: np.ndarray = np.zeros((self.ROWS, self.COLS), dtype=np.int8)
        self.current_player: int = 1
        self.done: bool = False
        self.winner: Optional[int] = None
        self.move_count: int = 0

        # Per-column stacks: _col_stack[c] stores rows played in column c
        # (most recent at index -1). Enables O(1) undo.
        self._col_stack: List[List[int]] = [[] for _ in range(self.COLS)]
        # Global move stack for full undo: list of (row, col) tuples
        self._move_stack: List[Tuple[int, int]] = []

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self.board[:] = 0
        self.current_player = 1
        self.done = False
        self.winner = None
        self.move_count = 0
        for s in self._col_stack:
            s.clear()
        self._move_stack.clear()

    def get_valid_moves(self) -> List[int]:
        """Columns where the top row is still empty."""
        return [c for c in range(self.COLS) if self.board[0][c] == 0]

    def is_valid_move(self, col: int) -> bool:
        return 0 <= col < self.COLS and self.board[0][col] == 0

    def make_move(self, col: int) -> None:
        """Drop current_player's piece into column col."""
        if self.done:
            raise ValueError("Game is already finished.")
        if not self.is_valid_move(col):
            raise ValueError(f"Invalid move: column {col} is full or out of range.")

        row = self._get_next_row(col)
        self.board[row][col] = self.current_player
        self._col_stack[col].append(row)
        self._move_stack.append((row, col))
        self.move_count += 1

        self._check_terminal(row, col)
        if not self.done:
            self.current_player = 3 - self.current_player

    def undo_move(self) -> None:
        """Undo the last move. O(1) via per-column stack."""
        if not self._move_stack:
            raise ValueError("No moves to undo.")
        row, col = self._move_stack.pop()
        self._col_stack[col].pop()

        if self.done:
            who_played = self.current_player
        else:
            who_played = 3 - self.current_player

        self.board[row][col] = 0
        self.move_count -= 1
        self.done = False
        self.winner = None
        self.current_player = who_played

    # ------------------------------------------------------------------
    # State encoding
    # ------------------------------------------------------------------

    def get_state_key(self, perspective_player: Optional[int] = None) -> tuple:
        """Hashable state for tabular Q-learning."""
        flat = self.board.flatten()
        if perspective_player is None:
            return tuple(flat)
        return tuple(
            1 if c == perspective_player else (-1 if c != 0 else 0)
            for c in flat
        )

    def get_state_array(self, perspective_player: int) -> np.ndarray:
        """Float32 flat array for DQN: own=+1, opp=-1, empty=0."""
        flat = self.board.flatten().astype(np.float32)
        result = np.zeros(self.STATE_SIZE, dtype=np.float32)
        result[flat == perspective_player] = 1.0
        result[(flat != 0) & (flat != perspective_player)] = -1.0
        return result

    def heuristic_score(self, player: int) -> float:
        """
        Heuristic board evaluation for depth-limited minimax.

        Improvements over the original:
        - Row-weighted center-column bonus: bottom rows are settled earlier
          and participate in more winning paths, so they score higher.
        - Opponent center pieces penalised symmetrically.
        - Secondary bonus for the two columns adjacent to center (cols 2 & 4).
        - Improved window scores (see _evaluate_window).
        """
        opponent = 3 - player
        score = 0.0
        center = self.COLS // 2

        # Row-weighted center column bonus
        # board[0]=top, board[5]=bottom; bottom pieces are settled first and
        # support more vertical winning paths, so they score higher.
        for r in range(self.ROWS):
            row_w = (r + 1) / self.ROWS   # bottom (r=5) → 1.0, top (r=0) → ~0.17
            cell = self.board[r][center]
            if cell == player:
                score += 3.0 * row_w
            elif cell == opponent:
                score -= 3.0 * row_w   # symmetric penalty

        # Secondary bonus for columns adjacent to center
        for c in (center - 1, center + 1):
            for r in range(self.ROWS):
                cell = self.board[r][c]
                if cell == player:
                    score += 1.0
                elif cell == opponent:
                    score -= 1.0

        # All length-4 windows (horizontal, vertical, both diagonals)
        score += self._score_all_windows(player, opponent)
        return score

    def _score_all_windows(self, player: int, opponent: int) -> float:
        score = 0.0
        b = self.board

        # Horizontal
        for r in range(self.ROWS):
            row = b[r]
            for c in range(self.COLS - 3):
                score += _evaluate_window(
                    int(row[c]), int(row[c+1]), int(row[c+2]), int(row[c+3]),
                    player, opponent
                )

        # Vertical
        for c in range(self.COLS):
            for r in range(self.ROWS - 3):
                score += _evaluate_window(
                    int(b[r][c]), int(b[r+1][c]), int(b[r+2][c]), int(b[r+3][c]),
                    player, opponent
                )

        # Diagonal (top-left to bottom-right)
        for r in range(self.ROWS - 3):
            for c in range(self.COLS - 3):
                score += _evaluate_window(
                    int(b[r][c]), int(b[r+1][c+1]), int(b[r+2][c+2]), int(b[r+3][c+3]),
                    player, opponent
                )

        # Diagonal (bottom-left to top-right)
        for r in range(3, self.ROWS):
            for c in range(self.COLS - 3):
                score += _evaluate_window(
                    int(b[r][c]), int(b[r-1][c+1]), int(b[r-2][c+2]), int(b[r-3][c+3]),
                    player, opponent
                )

        return score

    # ------------------------------------------------------------------
    # Terminal check
    # ------------------------------------------------------------------

    def _get_next_row(self, col: int) -> int:
        """Lowest empty row in column (scans bottom-up)."""
        for r in range(self.ROWS - 1, -1, -1):
            if self.board[r][col] == 0:
                return r
        raise ValueError(f"Column {col} is full.")

    def _check_terminal(self, row: int, col: int) -> None:
        """
        Efficiently check if the piece placed at (row, col) caused a win.
        Only checks lines passing through (row, col).
        """
        p = self.current_player
        b = self.board

        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1
            for sign in (1, -1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < self.ROWS and 0 <= c < self.COLS and b[r][c] == p:
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= 4:
                self.done = True
                self.winner = p
                return

        if self.move_count == self.ROWS * self.COLS:
            self.done = True
            self.winner = 0

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def clone(self) -> "Connect4":
        g = Connect4.__new__(Connect4)
        g.board = self.board.copy()
        g.current_player = self.current_player
        g.done = self.done
        g.winner = self.winner
        g.move_count = self.move_count
        g._col_stack = [list(s) for s in self._col_stack]
        g._move_stack = list(self._move_stack)
        return g

    def render(self) -> str:
        sym = {0: ".", 1: "X", 2: "O"}
        header = " ".join(str(c) for c in range(self.COLS))
        divider = "-" * (self.COLS * 2 - 1)
        rows = [" ".join(sym[self.board[r][c]] for c in range(self.COLS)) for r in range(self.ROWS)]
        return "\n".join([header, divider] + rows)

    def print_board(self) -> None:
        print("\n" + self.render() + "\n")

    def __repr__(self) -> str:
        return f"Connect4(player={self.current_player}, moves={self.move_count}, done={self.done})"
