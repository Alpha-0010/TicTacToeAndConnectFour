# -*- coding: utf-8 -*-
"""
TicTacToe & Connect4  —  Interactive Tkinter GUI
=================================================
Run:  python gui.py

Controls
--------
  Human vs Human  : click a cell (TTT) or a column (C4) on your turn
  Human vs AI     : click to make your move; AI responds automatically
  AI vs AI        : adjust "AI Delay" and press New Game to watch
  F11 / Escape    : toggle fullscreen
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ─────────────────────────────────────────────────────────────
# Colour palette
# ─────────────────────────────────────────────────────────────
BG        = "#1a1a2e"
SIDEBAR   = "#16213e"
CARD      = "#0f3460"
ACCENT    = "#e94560"
ACCENT2   = "#4fc3f7"
SUCCESS   = "#43a047"
WARNING   = "#ffa726"
TEXT      = "#eceff1"
TEXT_DIM  = "#90a4ae"
BTN       = "#1e3a5f"
BTN_HOV   = "#2a4f7a"

# Board colours
TTT_BG    = "#eceff1"
TTT_GRID  = "#37474f"
TTT_X     = "#e94560"
TTT_O     = "#4fc3f7"
TTT_WIN   = "#ffa726"

C4_BOARD  = "#1565c0"
C4_EMPTY  = "#0d47a1"
C4_P1     = "#fdd835"   # yellow
C4_P2     = "#e53935"   # red
C4_HOVER  = "#bbdefb"


# ─────────────────────────────────────────────────────────────
# Agent factory
# ─────────────────────────────────────────────────────────────
AGENT_CHOICES = ["Human", "Minimax", "Minimax + AB",
                 "MCTS", "Q-Learning", "DQN",
                 "DefaultOpponent", "Random"]


def _build_agent(agent_type: str, game_name: str,
                 depth: int, epsilon: float, model_path: str):
    """Instantiate an agent.  Returns None for Human."""
    from agents.default_opponent import DefaultOpponent, RandomAgent

    if agent_type == "Human":
        return None

    if agent_type == "DefaultOpponent":
        return DefaultOpponent()

    if agent_type == "Random":
        return RandomAgent()

    if agent_type in ("Minimax", "Minimax + AB"):
        from agents.minimax import MinimaxAgent
        d = None if depth == 0 else depth
        return MinimaxAgent(use_alpha_beta=(agent_type == "Minimax + AB"),
                            max_depth=d)

    if agent_type == "MCTS":
        from agents.mcts import MCTSAgent
        sims = 300 if game_name == "connect4" else 1000
        return MCTSAgent(n_simulations=sims)

    if agent_type == "Q-Learning":
        from agents.qlearning import QLearningAgent
        n_actions = 9 if game_name == "tictactoe" else 7
        agent = QLearningAgent(n_actions=n_actions, epsilon=epsilon)
        path = model_path or f"models/qlearning_{game_name}.pkl"
        if os.path.exists(path):
            agent.load(path)
        else:
            messagebox.showwarning("Model not found",
                f"No Q-table at:\n{path}\n\nAgent will play randomly.")
        agent.epsilon = epsilon
        return agent

    if agent_type == "DQN":
        try:
            from agents.dqn import DQNAgent
        except ImportError:
            messagebox.showerror("PyTorch missing",
                "DQN requires PyTorch.\npip install torch")
            return None
        if game_name == "tictactoe":
            agent = DQNAgent(state_size=9,  action_size=9,
                             hidden_sizes=(128, 64))
        else:
            agent = DQNAgent(state_size=42, action_size=7,
                             hidden_sizes=(256, 256))
        path = model_path or f"models/dqn_{game_name}.pt"
        if os.path.exists(path):
            agent.load(path)
        else:
            messagebox.showwarning("Model not found",
                f"No DQN model at:\n{path}\n\nAgent will play randomly.")
        agent.epsilon = epsilon
        return agent

    raise ValueError(f"Unknown agent type: {agent_type}")


# ─────────────────────────────────────────────────────────────
# Sidebar  (agent + game settings)
# ─────────────────────────────────────────────────────────────
class Sidebar(tk.Frame):

    def __init__(self, parent, on_start, **kw):
        super().__init__(parent, bg=SIDEBAR, width=260, **kw)
        self.pack_propagate(False)
        self._on_start = on_start
        self._build()

    # ── construction ────────────────────────────────────────
    def _build(self):
        pad = dict(padx=14, pady=5)

        # Title
        tk.Label(self, text="Game Settings",
                 bg=SIDEBAR, fg=ACCENT2,
                 font=("Segoe UI", 13, "bold")).pack(pady=(18, 6))

        # ── Game selector ────────────────────────────────────
        self._section("Game")
        gf = tk.Frame(self, bg=SIDEBAR)
        gf.pack(fill="x", **pad)
        self.game_var = tk.StringVar(value="TicTacToe")
        for g in ("TicTacToe", "Connect4"):
            tk.Radiobutton(
                gf, text=g, variable=self.game_var, value=g,
                bg=SIDEBAR, fg=TEXT, selectcolor=ACCENT,
                activebackground=SIDEBAR, activeforeground=TEXT,
                font=("Segoe UI", 10),
            ).pack(side="left", padx=8)

        # ── Player 1 ─────────────────────────────────────────
        self._section("Player 1  ( X / Yellow )")
        self.p1_var  = self._combo(AGENT_CHOICES, "Human")
        self.p1_var.trace_add("write", self._sync_widgets)

        # ── Player 2 ─────────────────────────────────────────
        self._section("Player 2  ( O / Red )")
        self.p2_var  = self._combo(AGENT_CHOICES, "Minimax + AB")
        self.p2_var.trace_add("write", self._sync_widgets)

        # ── Depth ────────────────────────────────────────────
        self._section("Minimax Depth  (0 = full)")
        df = tk.Frame(self, bg=SIDEBAR); df.pack(fill="x", **pad)
        self.depth_var = tk.StringVar(value="6")
        tk.Spinbox(df, from_=0, to=20, textvariable=self.depth_var,
                   width=6, bg=BTN, fg=TEXT, insertbackground=TEXT,
                   buttonbackground=BTN, relief="flat",
                   font=("Segoe UI", 10)).pack(side="left")
        self._depth_lbl = tk.Label(df, text="  (ignored if no Minimax)",
                                   bg=SIDEBAR, fg=TEXT_DIM,
                                   font=("Segoe UI", 8))
        self._depth_lbl.pack(side="left")

        # ── AI delay ─────────────────────────────────────────
        self._section("AI Move Delay  (seconds)")
        sf = tk.Frame(self, bg=SIDEBAR); sf.pack(fill="x", **pad)
        self.delay_var = tk.DoubleVar(value=0.4)
        tk.Scale(sf, from_=0.0, to=3.0, resolution=0.1,
                 variable=self.delay_var, orient="horizontal",
                 bg=SIDEBAR, fg=TEXT, troughcolor=BTN,
                 highlightthickness=0, length=220,
                 font=("Segoe UI", 8)).pack()

        # ── Model path ───────────────────────────────────────
        self._section("RL Model Path  (optional)")
        mf = tk.Frame(self, bg=SIDEBAR); mf.pack(fill="x", **pad)
        self.model_var = tk.StringVar()
        self._model_entry = tk.Entry(
            mf, textvariable=self.model_var,
            width=18, bg=BTN, fg=TEXT,
            insertbackground=TEXT, relief="flat",
            font=("Segoe UI", 9))
        self._model_entry.pack(side="left", fill="x", expand=True)
        tk.Button(mf, text="…", command=self._browse,
                  bg=BTN, fg=TEXT, relief="flat", padx=5,
                  cursor="hand2").pack(side="left", padx=(4, 0))

        # ── Buttons ──────────────────────────────────────────
        tk.Frame(self, bg=ACCENT2, height=1).pack(fill="x",
                                                   padx=14, pady=(12, 6))

        self.start_btn = self._btn("▶  New Game", self._on_start, SUCCESS)
        self.start_btn.pack(fill="x", padx=14, pady=3)

        self.stop_btn  = self._btn("■  Stop",    None, ACCENT, state="disabled")
        self.stop_btn.pack(fill="x", padx=14, pady=3)

        # ── Scoreboard ───────────────────────────────────────
        tk.Frame(self, bg=ACCENT2, height=1).pack(fill="x",
                                                   padx=14, pady=(10, 4))
        tk.Label(self, text="Score", bg=SIDEBAR, fg=TEXT_DIM,
                 font=("Segoe UI", 9, "bold")).pack()
        self.score_lbl = tk.Label(
            self, text="P1: 0   Draw: 0   P2: 0",
            bg=SIDEBAR, fg=TEXT, font=("Consolas", 11, "bold"))
        self.score_lbl.pack(pady=2)
        tk.Button(self, text="Reset Scores",
                  command=None,       # wired by App
                  bg=BTN, fg=TEXT_DIM, relief="flat",
                  font=("Segoe UI", 8), cursor="hand2"
                  ).pack(pady=(0, 8))
        # keep reference for App to wire the command
        self._reset_btn = self.winfo_children()[-1]

        self._sync_widgets()

    def _section(self, title):
        tk.Label(self, text=title.upper(),
                 bg=SIDEBAR, fg=TEXT_DIM,
                 font=("Segoe UI", 8, "bold")).pack(
            anchor="w", padx=14, pady=(10, 0))

    def _combo(self, values, default):
        var = tk.StringVar(value=default)
        cb  = ttk.Combobox(self, textvariable=var,
                           values=values, state="readonly",
                           font=("Segoe UI", 10), width=20)
        cb.pack(padx=14, pady=3, anchor="w")
        return var

    def _btn(self, text, cmd, bg=BTN, state="normal"):
        return tk.Button(self, text=text, command=cmd,
                         bg=bg, fg="white", relief="flat",
                         font=("Segoe UI", 10, "bold"),
                         activebackground=BTN_HOV, activeforeground="white",
                         pady=7, cursor="hand2", state=state)

    def _browse(self):
        path = filedialog.askopenfilename(
            title="Select model",
            filetypes=[("Model files", "*.pkl *.pt"), ("All files", "*.*")],
            initialdir="models")
        if path:
            self.model_var.set(path)

    def _sync_widgets(self, *_):
        """Grey out depth spinner when no Minimax agent is selected."""
        uses_mm = any(v in ("Minimax", "Minimax + AB")
                      for v in (self.p1_var.get(), self.p2_var.get()))
        state = "normal" if uses_mm else "disabled"
        for w in self.winfo_children():
            if isinstance(w, tk.Spinbox):
                w.config(state=state)

    # ── Public getters ───────────────────────────────────────
    def game(self)       -> str:   return self.game_var.get()
    def p1_type(self)    -> str:   return self.p1_var.get()
    def p2_type(self)    -> str:   return self.p2_var.get()
    def depth(self)      -> int:
        try:
            return int(self.depth_var.get())
        except (ValueError, TypeError):
            return 6
    def delay_ms(self)   -> int:   return max(1, int(self.delay_var.get() * 1000))
    def model_path(self) -> str:   return self.model_var.get()
    def epsilon(self)    -> float: return 0.0


# ─────────────────────────────────────────────────────────────
# Move log panel
# ─────────────────────────────────────────────────────────────
class MoveLog(tk.Frame):

    def __init__(self, parent, **kw):
        super().__init__(parent, bg=SIDEBAR, **kw)
        tk.Label(self, text="MOVE LOG", bg=SIDEBAR, fg=TEXT_DIM,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w",
                                                     padx=10, pady=(10, 2))
        self._text = tk.Text(
            self, width=22, bg=BTN, fg=TEXT_DIM,
            font=("Consolas", 9), relief="flat",
            state="disabled", wrap="word")
        sb = ttk.Scrollbar(self, command=self._text.yview)
        self._text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y", padx=(0, 4), pady=(0, 6))
        self._text.pack(side="left", fill="both", expand=True,
                        padx=(10, 0), pady=(0, 6))

    def append(self, msg: str):
        self._text.config(state="normal")
        self._text.insert("end", msg + "\n")
        self._text.see("end")
        self._text.config(state="disabled")

    def clear(self):
        self._text.config(state="normal")
        self._text.delete("1.0", "end")
        self._text.config(state="disabled")


# ─────────────────────────────────────────────────────────────
# Board canvas
# ─────────────────────────────────────────────────────────────
class BoardCanvas(tk.Canvas):
    """Pure drawing canvas — no game logic."""

    WIN_COMBOS_TTT = [
        (0,1,2),(3,4,5),(6,7,8),
        (0,3,6),(1,4,7),(2,5,8),
        (0,4,8),(2,4,6),
    ]

    def __init__(self, parent, **kw):
        super().__init__(parent, bg=BG, highlightthickness=0, **kw)
        self._hover_col = -1
        # Cached geometry for hit-testing
        self._ttt_cell   = 120
        self._c4_cell    = 70
        self._c4_margin  = 10

    # ── Public ──────────────────────────────────────────────
    def set_hover(self, col: int):
        self._hover_col = col

    def draw_tictactoe(self, game=None, dim=False):
        self.delete("all")
        W = max(self.winfo_width(),  360)
        H = max(self.winfo_height(), 360)
        size = min(W, H) - 20
        ox   = (W - size) // 2
        oy   = (H - size) // 2
        cell = size // 3
        self._ttt_cell = cell
        self._ttt_ox   = ox
        self._ttt_oy   = oy

        lw = max(2, cell // 22)
        pw = max(5, cell // 12)

        # Board background
        self.create_rectangle(ox, oy, ox+size, oy+size,
                               fill=TTT_BG, outline="")

        # Grid lines
        for i in (1, 2):
            self.create_line(ox + i*cell, oy + 6,
                              ox + i*cell, oy + size - 6,
                              fill=TTT_GRID, width=lw)
            self.create_line(ox + 6,       oy + i*cell,
                              ox + size - 6, oy + i*cell,
                              fill=TTT_GRID, width=lw)

        if game is None:
            # Draw faint "click to start" hint
            self.create_text(ox + size//2, oy + size//2,
                              text="Press  ▶ New Game  to start",
                              fill=TEXT_DIM, font=("Segoe UI", 13))
            return

        board = game.board
        pad   = max(16, cell // 3)

        for idx in range(9):
            r, c  = divmod(idx, 3)
            cx = ox + c * cell + cell // 2
            cy = oy + r * cell + cell // 2
            v  = int(board[idx])
            if v == 0:
                continue
            if v == 1:      # X
                self.create_line(cx-pad, cy-pad, cx+pad, cy+pad,
                                  fill=TTT_X, width=pw, capstyle="round")
                self.create_line(cx+pad, cy-pad, cx-pad, cy+pad,
                                  fill=TTT_X, width=pw, capstyle="round")
            else:           # O
                self.create_oval(cx-pad, cy-pad, cx+pad, cy+pad,
                                  outline=TTT_O, width=pw)

        # Win line
        if game.done and game.winner:
            wp = game.winner
            for combo in self.WIN_COMBOS_TTT:
                if all(int(board[i]) == wp for i in combo):
                    r0, c0 = divmod(combo[0], 3)
                    r2, c2 = divmod(combo[2], 3)
                    x0 = ox + c0 * cell + cell // 2
                    y0 = oy + r0 * cell + cell // 2
                    x2 = ox + c2 * cell + cell // 2
                    y2 = oy + r2 * cell + cell // 2
                    self.create_line(x0, y0, x2, y2,
                                      fill=TTT_WIN, width=max(6, cell//14),
                                      dash=(12, 5), capstyle="round")
                    break

    def draw_connect4(self, game=None):
        self.delete("all")
        ROWS, COLS = 6, 7
        W = max(self.winfo_width(),  560)
        H = max(self.winfo_height(), 500)

        cell  = max(44, min((W - 30) // COLS, (H - 60) // (ROWS + 1)))
        MARGIN = max(10, (W - COLS * cell) // 2)
        self._c4_cell   = cell
        self._c4_margin = MARGIN

        board_w = COLS * cell
        board_h = ROWS * cell
        bx = MARGIN
        by = cell + 20          # leave one row at top for drop preview

        pad  = max(4, cell // 11)
        pr   = max(12, cell // 3)      # preview disc radius
        fs   = max(8, cell // 8)       # font size

        # Column hover highlight
        hc = self._hover_col
        if 0 <= hc < COLS:
            self.create_rectangle(bx + hc * cell, 0,
                                   bx + (hc+1) * cell, by + board_h,
                                   fill=C4_HOVER, outline="", stipple="gray25")

        # Board body
        self.create_rectangle(bx, by, bx + board_w, by + board_h,
                               fill=C4_BOARD, outline="")

        # Holes
        p_col = {0: C4_EMPTY, 1: C4_P1, 2: C4_P2}
        board  = game.board if game else None
        for r in range(ROWS):
            for c in range(COLS):
                cx = bx + c * cell + cell // 2
                cy = by + r * cell + cell // 2
                v  = int(board[r][c]) if board is not None else 0
                self.create_oval(cx - cell//2 + pad, cy - cell//2 + pad,
                                  cx + cell//2 - pad, cy + cell//2 - pad,
                                  fill=p_col[v], outline="")

        # Drop preview disc at top
        if game and not game.done and 0 <= hc < COLS:
            if hc in game.get_valid_moves():
                cx = bx + hc * cell + cell // 2
                cy = cell // 2 + 10
                pc = C4_P1 if game.current_player == 1 else C4_P2
                self.create_oval(cx - pr, cy - pr, cx + pr, cy + pr,
                                  fill=pc, outline="white", width=2)

        # Column labels
        for c in range(COLS):
            self.create_text(bx + c * cell + cell // 2,
                              by + board_h + max(6, cell // 8),
                              text=str(c), fill=TEXT_DIM,
                              font=("Segoe UI", fs))

        # No-game placeholder
        if game is None:
            self.create_text(W // 2, (by + board_h // 2),
                              text="Press  ▶ New Game  to start",
                              fill=TEXT_DIM, font=("Segoe UI", 13))
            return

        # Win highlight
        if game.done and game.winner:
            self._draw_c4_win(game, bx, by, cell)

    def _draw_c4_win(self, game, bx, by, cell):
        b, p = game.board, game.winner
        ROWS, COLS = 6, 7
        for dr, dc in ((0,1),(1,0),(1,1),(1,-1)):
            for r in range(ROWS):
                for c in range(COLS):
                    cells = []
                    for i in range(4):
                        rr, cc = r + i*dr, c + i*dc
                        if 0 <= rr < ROWS and 0 <= cc < COLS \
                                and int(b[rr][cc]) == p:
                            cells.append((rr, cc))
                        else:
                            break
                    if len(cells) == 4:
                        (r0,c0),(r3,c3) = cells[0], cells[3]
                        x0 = bx + c0*cell + cell//2
                        y0 = by + r0*cell + cell//2
                        x3 = bx + c3*cell + cell//2
                        y3 = by + r3*cell + cell//2
                        self.create_line(x0, y0, x3, y3,
                                          fill="white", width=6,
                                          dash=(12, 5), capstyle="round")
                        return

    # ── Hit-testing ─────────────────────────────────────────
    def ttt_action(self, x, y) -> Optional[int]:
        cell = self._ttt_cell
        if cell <= 0:
            return None
        ox = getattr(self, "_ttt_ox", 0)
        oy = getattr(self, "_ttt_oy", 0)
        col = (x - ox) // cell
        row = (y - oy) // cell
        if 0 <= row < 3 and 0 <= col < 3:
            return row * 3 + col
        return None

    def c4_col(self, x) -> int:
        cell = self._c4_cell
        if cell <= 0:
            return -1
        col = (x - self._c4_margin) // cell
        return int(col) if 0 <= col < 7 else -1


# ─────────────────────────────────────────────────────────────
# Main application
# ─────────────────────────────────────────────────────────────
class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("TicTacToe & Connect4  —  AI Algorithms")
        self.configure(bg=BG)
        self.geometry("1080x680")
        self.minsize(800, 560)

        # ── Game state ──────────────────────────────────────
        self._game       = None
        self._agents     = [None, None]
        self._atypes     = ["Human", "Human"]
        self._running    = False
        self._human_turn = False
        self._ai_busy    = False
        self._gen        = 0
        self._score      = {1: 0, 2: 0, "draw": 0}
        self._resize_id  = None

        # ── Keyboard ────────────────────────────────────────
        self.bind("<F11>",    lambda e: self._toggle_fs())
        self.bind("<Escape>", lambda e: self._exit_fs())
        self._fullscreen = False

        self._build_layout()
        self._center_window()
        self.after(120, self._draw_idle)

    # ── Layout ──────────────────────────────────────────────
    def _build_layout(self):
        # Left sidebar
        self._sidebar = Sidebar(self, on_start=self._new_game)
        self._sidebar.pack(side="left", fill="y")

        # Thin separator
        tk.Frame(self, bg=CARD, width=2).pack(side="left", fill="y")

        # Right: status bar + canvas + log
        right = tk.Frame(self, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        # Status bar
        self._status_var = tk.StringVar(value="Select agents and press  ▶ New Game")
        self._status_lbl = tk.Label(
            right, textvariable=self._status_var,
            bg=CARD, fg=ACCENT2,
            font=("Segoe UI", 12, "bold"),
            anchor="center", pady=8)
        self._status_lbl.pack(fill="x")

        # Canvas + log row
        mid = tk.Frame(right, bg=BG)
        mid.pack(fill="both", expand=True)

        self._canvas = BoardCanvas(mid)
        self._canvas.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        self._canvas.bind("<Button-1>",  self._on_click)
        self._canvas.bind("<Motion>",    self._on_motion)
        self._canvas.bind("<Leave>",     self._on_leave)
        self._canvas.bind("<Configure>", self._on_resize)

        self._log = MoveLog(mid, width=200)
        self._log.pack(side="right", fill="y")

        # Wire stop button and reset scores
        self._sidebar.stop_btn.config(command=self._stop_game)
        self._sidebar._reset_btn.config(command=self._reset_scores)

    def _center_window(self):
        self.update_idletasks()
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        w  = self.winfo_width()
        h  = self.winfo_height()
        self.geometry(f"+{(sw - w)//2}+{(sh - h)//2}")

    # ── Fullscreen ──────────────────────────────────────────
    def _toggle_fs(self):
        self._fullscreen = not self._fullscreen
        self.attributes("-fullscreen", self._fullscreen)

    def _exit_fs(self):
        if self._fullscreen:
            self._toggle_fs()

    # ── Canvas resize (debounced) ────────────────────────────
    def _on_resize(self, _=None):
        if self._resize_id:
            self.after_cancel(self._resize_id)
        self._resize_id = self.after(50, self._refresh)

    # ── Draw idle board ─────────────────────────────────────
    def _draw_idle(self):
        if self._is_ttt():
            self._canvas.draw_tictactoe(None)
        else:
            self._canvas.draw_connect4(None)

    def _refresh(self):
        if not self._ai_busy:
            if self._is_ttt():
                self._canvas.draw_tictactoe(self._game)
            else:
                self._canvas.draw_connect4(self._game)

    def _is_ttt(self) -> bool:
        return self._sidebar.game() == "TicTacToe"

    # ── New Game ────────────────────────────────────────────
    def _new_game(self):
        self._abort()

        game_name = "tictactoe" if self._is_ttt() else "connect4"
        t1 = self._sidebar.p1_type()
        t2 = self._sidebar.p2_type()
        d  = self._sidebar.depth()
        ep = self._sidebar.epsilon()
        mp = self._sidebar.model_path()

        # Guard: unlimited depth on Connect4 will hang
        for t in (t1, t2):
            if t in ("Minimax", "Minimax + AB") and d == 0 \
                    and game_name == "connect4":
                messagebox.showwarning(
                    "Depth Warning",
                    "Depth 0 (unlimited) on Connect4 will hang the app.\n"
                    "Please set depth ≥ 1  (recommended: 4 – 6).")
                return

        try:
            a1 = _build_agent(t1, game_name, d, ep, mp)
            a2 = _build_agent(t2, game_name, d, ep, mp)
        except Exception as exc:
            messagebox.showerror("Agent Error", str(exc))
            return

        self._agents  = [a1, a2]
        self._atypes  = [t1, t2]
        self._gen    += 1

        if self._is_ttt():
            from games.tictactoe import TicTacToe
            self._game = TicTacToe()
        else:
            from games.connect4 import Connect4
            self._game = Connect4()

        self._game.reset()
        self._running    = True
        self._human_turn = False
        self._ai_busy    = False
        self._canvas.set_hover(-1)

        self._log.clear()
        self._log.append(f"Game  : {self._sidebar.game()}")
        self._log.append(f"P1    : {t1}")
        self._log.append(f"P2    : {t2}")
        self._log.append("─" * 22)

        self._sidebar.start_btn.config(state="disabled")
        self._sidebar.stop_btn.config(state="normal")

        self._refresh()
        self._next_move()

    def _abort(self):
        self._running    = False
        self._human_turn = False
        self._ai_busy    = False
        self._gen       += 1
        self._sidebar.start_btn.config(state="normal")
        self._sidebar.stop_btn.config(state="disabled")

    def _stop_game(self):
        self._abort()
        self._status_var.set("Stopped.  Press  ▶ New Game  to play again.")

    def _reset_scores(self):
        self._score = {1: 0, 2: 0, "draw": 0}
        self._update_score()

    # ── Game loop ───────────────────────────────────────────
    def _next_move(self):
        if not self._running or self._game is None or self._game.done:
            return

        p     = self._game.current_player
        atype = self._atypes[p - 1]

        if atype == "Human":
            self._human_turn = True
            sym = "X" if p == 1 else "O"
            self._status_var.set(
                f"Player {p}  [{sym}]  —  your turn  (click to play)")
        else:
            self._human_turn = False
            self._status_var.set(
                f"Player {p}  [{self._atypes[p-1]}]  —  thinking…")
            self.after(self._sidebar.delay_ms(), self._ai_move)

    def _ai_move(self):
        if not self._running or self._game is None or self._game.done:
            return

        p       = self._game.current_player
        agent   = self._agents[p - 1]
        gen     = self._gen
        snap    = self._game
        self._ai_busy = True

        def _worker():
            try:
                action = agent.select_action(snap, p)
            except Exception as ex:
                self._ai_busy = False
                self.after(0, lambda: messagebox.showerror("AI Error", str(ex)))
                return
            self._ai_busy = False
            self.after(0, lambda: self._apply(action, gen))

        threading.Thread(target=_worker, daemon=True).start()

    def _apply(self, action: int, gen: int):
        if gen != self._gen or not self._running or self._game is None:
            return

        p   = self._game.current_player
        sym = "X" if p == 1 else "O"

        try:
            self._game.make_move(action)
        except ValueError as ex:
            self._log.append(f"✗ invalid move {action}: {ex}")
            self._next_move()
            return

        label = f"col {action}" if not self._is_ttt() else f"cell {action}"
        self._log.append(f"P{p} [{sym}]: {label}")
        self._refresh()

        if self._game.done:
            self._game_over()
        else:
            self._next_move()

    def _game_over(self):
        g = self._game
        if g.winner == 0 or g.winner is None:
            msg = "Draw!"
            self._score["draw"] += 1
        elif g.winner == 1:
            msg = f"🏆  Player 1  ({self._atypes[0]})  wins!"
            self._score[1] += 1
        else:
            msg = f"🏆  Player 2  ({self._atypes[1]})  wins!"
            self._score[2] += 1

        self._log.append("─" * 22)
        self._log.append(msg)
        self._update_score()
        self._status_var.set(msg)

        self._running    = False
        self._human_turn = False
        self._ai_busy    = False

        self._sidebar.start_btn.config(state="normal")
        self._sidebar.stop_btn.config(state="disabled")
        self._refresh()

    # ── Human input ─────────────────────────────────────────
    def _on_click(self, event):
        if not self._human_turn or not self._running or self._game is None:
            return

        if self._is_ttt():
            action = self._canvas.ttt_action(event.x, event.y)
        else:
            action = self._canvas.c4_col(event.x)

        if action is None or action < 0:
            return
        if action not in self._game.get_valid_moves():
            self._log.append(f"✗ Cell/col {action} not available")
            return

        self._human_turn = False
        self._apply(action, self._gen)

    def _on_motion(self, event):
        if not self._is_ttt() and self._running and self._human_turn:
            col = self._canvas.c4_col(event.x)
            if col != self._canvas._hover_col:
                self._canvas.set_hover(col)
                if not self._ai_busy:
                    self._canvas.draw_connect4(self._game)

    def _on_leave(self, _=None):
        if self._canvas._hover_col != -1:
            self._canvas.set_hover(-1)
            if not self._ai_busy and not self._is_ttt():
                self._canvas.draw_connect4(self._game)

    # ── Score ────────────────────────────────────────────────
    def _update_score(self):
        s = self._score
        self._sidebar.score_lbl.config(
            text=f"P1: {s[1]}   Draw: {s['draw']}   P2: {s[2]}")


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()
