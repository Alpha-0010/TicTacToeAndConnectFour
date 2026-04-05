"""
Minimax agent with optional alpha-beta pruning, depth limiting, and
iterative-deepening (IDDFS).
"""
import math
import time
from typing import List, Optional

# Transposition-table entry flags for alpha-beta search
_TT_EXACT = 0   # value is the true minimax score within the search window
_TT_LOWER = 1   # value is a lower bound (beta cutoff occurred — true score >= stored)
_TT_UPPER = 2   # value is an upper bound (all moves failed low — true score <= stored)


class MinimaxAgent:

    def __init__(
        self,
        use_alpha_beta: bool = False,
        max_depth: Optional[int] = None,
        win_score: float = 1_000_000.0,
        timeout_seconds: Optional[float] = None,
        use_iterative_deepening: bool = False,
        use_transposition_table: bool = True,
    ):
        """
        Args:
            use_alpha_beta:            Enable alpha-beta pruning.
            max_depth:                 Search depth cap (None = unlimited).
            win_score:                 Base score for terminal wins/losses.
            timeout_seconds:           Abort search after this budget.
            use_iterative_deepening:   Search depth 1, 2, 3 … until timeout;
                                       reorders moves from each completed depth.
                                       Requires timeout_seconds to be set.
            use_transposition_table:   Cache evaluated positions to skip
                                       re-searching identical board states reached
                                       via different move orders (transpositions).
                                       Full-depth TT is persistent across calls;
                                       depth-limited TT is cleared each move.
        """
        self.use_alpha_beta = use_alpha_beta
        self.max_depth = max_depth
        self.win_score = win_score
        self.timeout_seconds = timeout_seconds
        self.use_iterative_deepening = use_iterative_deepening
        self.use_transposition_table = use_transposition_table

       
        self.nodes_visited: int = 0
        self.last_move_time: float = 0.0
        self.timed_out: bool = False

        self._start_time: float = 0.0

        
        self._trans_table: dict = {}

        
        self._tt_ab: dict = {}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def select_action(self, game, player: int) -> int:
        """
        Return the best legal action for `player` in the current game state.
        """
        self.nodes_visited = 0
        self.timed_out = False
        self._start_time = time.time()

        
        if self.use_transposition_table and self.max_depth is not None:
            self._tt_ab.clear()

        valid_moves = game.get_valid_moves()
        if not valid_moves:
            raise ValueError("No valid moves available.")

        ordered = self._order_moves(valid_moves, game)

        if self.use_iterative_deepening and self.timeout_seconds is not None:
            best_action = self._iddfs(game, player, ordered)
        else:
            best_action = self._fixed_depth_search(game, player, ordered)

        self.last_move_time = time.time() - self._start_time
        return best_action

    # ------------------------------------------------------------------
    # Fixed-depth search (original logic)
    # ------------------------------------------------------------------

    def _fixed_depth_search(self, game, player: int, ordered_moves: List[int]) -> int:
        """Single-pass search to self.max_depth."""
        best_action = ordered_moves[0]
        best_score = -math.inf
        alpha = -math.inf
        beta = math.inf

        try:
            for action in ordered_moves:
                game.make_move(action)
                self.nodes_visited += 1
                next_depth = None if self.max_depth is None else self.max_depth - 1
                try:
                    if self.use_alpha_beta:
                        score = self._minimax_ab(game, next_depth, alpha, beta, player)
                        alpha = max(alpha, score)
                    else:
                        score = self._minimax(game, next_depth, player)
                finally:
                    game.undo_move()
                if score > best_score:
                    best_score = score
                    best_action = action
        except _TimeoutException:
            self.timed_out = True

        return best_action

    # ------------------------------------------------------------------
    # Iterative-deepening search (IDDFS)
    # ------------------------------------------------------------------

    def _iddfs(self, game, player: int, ordered_moves: List[int]) -> int:
        """
        Search at depth 1, 2, 3, … until the time budget is exhausted or
        max_depth is reached.
        """
        best_action = ordered_moves[0]
        moves = list(ordered_moves)
        cap = self.max_depth if self.max_depth is not None else 100

        for depth in range(1, cap + 1):
            action, completed, scored = self._search_at_depth(game, player, depth, moves)
            best_action = action   # accept even partial results
            if completed and scored:
                # Re-sort for next iteration: best score first
                moves = [m for _, m in sorted(scored, key=lambda x: x[0], reverse=True)]
            if not completed:
                self.timed_out = True
                break

        return best_action

    def _search_at_depth(
        self,
        game,
        player: int,
        depth: int,
        moves: List[int],
    ):

        best_action = moves[0]
        best_score = -math.inf
        alpha = -math.inf
        beta = math.inf
        scored_moves: List = []

        try:
            for action in moves:
                game.make_move(action)
                self.nodes_visited += 1
                next_d = depth - 1
                try:
                    if self.use_alpha_beta:
                        score = self._minimax_ab(game, next_d, alpha, beta, player)
                        alpha = max(alpha, score)
                    else:
                        score = self._minimax(game, next_d, player)
                finally:
                    game.undo_move()
                scored_moves.append((score, action))
                if score > best_score:
                    best_score = score
                    best_action = action
            return best_action, True, scored_moves
        except _TimeoutException:
            return best_action, False, scored_moves

    # ------------------------------------------------------------------
    # Internal search
    # ------------------------------------------------------------------

    def _check_timeout(self) -> None:
        if (
            self.timeout_seconds is not None
            and (time.time() - self._start_time) > self.timeout_seconds
        ):
            raise _TimeoutException()

    def _minimax(self, game, depth: Optional[int], player: int) -> float:
        """Standard minimax without alpha-beta pruning."""
        self._check_timeout()
        self.nodes_visited += 1

        if game.done:
            return self._terminal_score(game, player, depth)

        if depth is not None and depth == 0:
            return game.heuristic_score(player)

        
        tt_key = None
        if depth is None:
            tt_key = (game.get_state_key(), player)
            if tt_key in self._trans_table:
                return self._trans_table[tt_key]

        next_depth = None if depth is None else depth - 1
        moves = self._order_moves(game.get_valid_moves(), game)

        if game.current_player == player:   # maximising
            best = -math.inf
            for action in moves:
                game.make_move(action)
                try:
                    val = self._minimax(game, next_depth, player)
                finally:
                    game.undo_move()
                best = max(best, val)
        else:                               
            best = math.inf
            for action in moves:
                game.make_move(action)
                try:
                    val = self._minimax(game, next_depth, player)
                finally:
                    game.undo_move()
                best = min(best, val)

        if tt_key is not None:
            self._trans_table[tt_key] = best
        return best

    def _minimax_ab(
        self,
        game,
        depth: Optional[int],
        alpha: float,
        beta: float,
        player: int,
    ) -> float:
        """
        Minimax with alpha-beta pruning and optional transposition table.
        """
        self._check_timeout()
        self.nodes_visited += 1

        if game.done:
            return self._terminal_score(game, player, depth)

        if depth is not None and depth == 0:
            return game.heuristic_score(player)

        # ---- Transposition table lookup (depth-limited only) ----------
        tt_key = None
        alpha_orig = alpha          # needed to determine flag after search
        if self.use_transposition_table and depth is not None:
            tt_key = (game.get_state_key(), player)
            if tt_key in self._tt_ab:
                tt_d, tt_flag, tt_score = self._tt_ab[tt_key]
                if tt_d >= depth:   # stored at same or greater depth → usable
                    if tt_flag == _TT_EXACT:
                        return tt_score
                    elif tt_flag == _TT_LOWER:   # true value >= tt_score
                        alpha = max(alpha, tt_score)
                    elif tt_flag == _TT_UPPER:   # true value <= tt_score
                        beta = min(beta, tt_score)
                    if alpha >= beta:
                        return tt_score             # window collapsed → cut off

        next_depth = None if depth is None else depth - 1
        moves = self._order_moves(game.get_valid_moves(), game)

        is_max_node = (game.current_player == player)
        cutoff = False

        if is_max_node:
            best = -math.inf
            for action in moves:
                game.make_move(action)
                try:
                    val = self._minimax_ab(game, next_depth, alpha, beta, player)
                finally:
                    game.undo_move()
                best = max(best, val)
                alpha = max(alpha, best)
                if beta <= alpha:
                    cutoff = True
                    break   # beta cut-off
        else:
            best = math.inf
            for action in moves:
                game.make_move(action)
                try:
                    val = self._minimax_ab(game, next_depth, alpha, beta, player)
                finally:
                    game.undo_move()
                best = min(best, val)
                beta = min(beta, best)
                if beta <= alpha:
                    cutoff = True
                    break   # alpha cut-off

        # ---- Transposition table store --------------------------------
        if tt_key is not None:
            if not cutoff:
                flag = _TT_EXACT
            elif is_max_node:
                flag = _TT_LOWER   # beta cutoff: true value >= best
            else:
                flag = _TT_UPPER   # alpha cutoff: true value <= best
            # Only overwrite if new entry is at least as deep as the old one
            if tt_key not in self._tt_ab or self._tt_ab[tt_key][0] <= depth:
                self._tt_ab[tt_key] = (depth, flag, best)

        return best

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _order_moves(moves: List[int], game) -> List[int]:
        """Sort moves by proximity to the board centre (better AB cutoffs)."""
        center = game.N_ACTIONS // 2
        return sorted(moves, key=lambda m: abs(m - center))

    def _terminal_score(self, game, player: int, depth: Optional[int]) -> float:
        """
        Score a finished game.
        A remaining depth bonus/penalty means we prefer faster wins and slower losses.
        """
        if game.winner == player:
            bonus = depth if depth is not None else 0
            return self.win_score + bonus
        elif game.winner == 0:
            return 0.0
        else:
            bonus = depth if depth is not None else 0
            return -(self.win_score + bonus)

    def __repr__(self) -> str:
        ab_str = "AB" if self.use_alpha_beta else "no-AB"
        depth_str = f"depth={self.max_depth}" if self.max_depth is not None else "full-depth"
        tt_str = "+TT" if self.use_transposition_table else ""
        return f"MinimaxAgent({ab_str}{tt_str}, {depth_str})"


class _TimeoutException(Exception):
    """Internal signal used to abort minimax when the time is exceeded."""
