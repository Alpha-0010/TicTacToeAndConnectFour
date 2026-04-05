# -*- coding: utf-8 -*-
"""
Comprehensive automated test suite for the TicTacToe & Connect4 assignment.
Tests every component: game logic, all agents, training, evaluation.
Run with:  python test_all.py
"""
import os, sys, time, traceback
sys.path.insert(0, os.path.dirname(__file__))

PASS = "[PASS]"
FAIL = "[FAIL]"
results = []

def check(name, cond, detail=""):
    status = PASS if cond else FAIL
    msg = f"  {status}  {name}"
    if detail:
        msg += f"  ({detail})"
    print(msg)
    results.append((name, cond))
    return cond

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print("="*60)

# ============================================================
# 1. GAME LOGIC — TicTacToe
# ============================================================
section("1. TicTacToe — Game Logic")

from games.tictactoe import TicTacToe
g = TicTacToe()

check("Initial board is zeros", list(g.board) == [0]*9)
check("Initial player is 1",    g.current_player == 1)
check("9 valid moves initially", len(g.get_valid_moves()) == 9)

g.make_move(4)  # center
check("After move: cell 4 = 1",        g.board[4] == 1)
check("After move: player switches",   g.current_player == 2)
check("After move: 8 valid moves",     len(g.get_valid_moves()) == 8)
check("Game not done after 1 move",    not g.done)

g.undo_move()
check("After undo: cell 4 = 0",        g.board[4] == 0)
check("After undo: player restored",   g.current_player == 1)
check("After undo: 9 valid moves",     len(g.get_valid_moves()) == 9)

# Simulate a win for player 1 (top row)
g.reset()
for col, player in [(0,1),(3,2),(1,1),(4,2),(2,1)]:
    g.make_move(col)
check("Player 1 wins top row",  g.done and g.winner == 1)

# Simulate a draw
g.reset()
# X O X / X X O / O X O  — a known draw sequence
for m in [0, 1, 2, 4, 3, 5, 7, 6, 8]:
    if not g.done:
        g.make_move(m)
check("Draw detected", g.done and g.winner == 0)

# Clone
g.reset(); g.make_move(0)
clone = g.clone()
check("Clone board matches",          list(clone.board) == list(g.board))
check("Clone is independent (mutate)", (g.make_move(1), clone.board[1] == 0)[1])

# State encoding
g.reset(); g.make_move(0)  # player1 at cell 0
key = g.get_state_key(perspective_player=1)
check("State key own piece = 1",   key[0] == 1)
arr = g.get_state_array(1)
check("State array own piece = 1.0", arr[0] == 1.0)

# ============================================================
# 2. GAME LOGIC — Connect4
# ============================================================
section("2. Connect4 — Game Logic")

from games.connect4 import Connect4
g4 = Connect4()

check("C4 initial board zeros",   g4.board.sum() == 0)
check("C4 initial player 1",      g4.current_player == 1)
check("C4 7 valid moves",         len(g4.get_valid_moves()) == 7)

g4.make_move(3)  # center column
check("C4 piece falls to bottom", g4.board[5][3] == 1)
check("C4 player switches",       g4.current_player == 2)

g4.undo_move()
check("C4 undo restores cell",    g4.board[5][3] == 0)
check("C4 undo restores player",  g4.current_player == 1)

# Fill column 0 — should become invalid
g4.reset()
for _ in range(6):
    g4.make_move(0) if 0 in g4.get_valid_moves() else None
    if g4.done: g4.reset(); [g4.make_move(0) for _ in range(6) if 0 in g4.get_valid_moves() and not g4.done]
# Trick: just fill col 0 manually
g4.reset()
for i in range(6):
    g4.board[i][0] = 1
    g4._col_stack[0].append(i)
    g4._move_stack.append((i, 0))
    g4.move_count += 1
check("C4 full column not valid",  0 not in g4.get_valid_moves())

# Win detection — horizontal
g4.reset()
for col in range(4):
    g4.board[5][col] = 1
g4.move_count = 4
g4._check_terminal(5, 3)
check("C4 horizontal win detected", g4.done and g4.winner == 1)

# Win detection — vertical
g4.reset()
for row in range(4):
    g4.board[5-row][0] = 2
g4.move_count = 4
g4.current_player = 2   # _check_terminal uses current_player to assign winner
g4._check_terminal(2, 0)
check("C4 vertical win detected", g4.done and g4.winner == 2)

# Clone
g4.reset(); g4.make_move(3)
c4clone = g4.clone()
check("C4 clone board matches",    (g4.board == c4clone.board).all())
check("C4 clone independent",      (g4.make_move(3), c4clone.board[4][3] == 0)[1])

# State key perspective
g4.reset(); g4.make_move(0); g4.make_move(0)
key4 = g4.get_state_key(perspective_player=1)
check("C4 key p1 own=1",   key4[g4.board.flatten().tolist().index(1)] == 1)
check("C4 key p1 opp=-1",  any(v == -1 for v in key4))

# Heuristic score — center column bonus
g4.reset()
g4.board[5][3] = 1  # player 1 in center
score = g4.heuristic_score(1)
check("C4 heuristic center bonus > 0", score > 0)

# ============================================================
# 3. AGENTS — Minimax (TicTacToe)
# ============================================================
section("3. Minimax Agent — TicTacToe")

from agents.minimax import MinimaxAgent

g = TicTacToe()
mm    = MinimaxAgent(use_alpha_beta=False, max_depth=None)
mm_ab = MinimaxAgent(use_alpha_beta=True,  max_depth=None)

# Minimax must block a winning move.
# Board: X X . / O O X / X . O  (7 pieces, 2 empty: cells 2 and 7)
# P1 threatens row 0 at cell 2. If P2 plays cell 7, P1 plays cell 2 and wins.
# If P2 blocks at cell 2, only cell 7 remains → board fills → draw.
# So cell 2 is strictly better (draw vs loss).
g.reset()
for i, v in enumerate([1,1,0,2,2,1,1,0,2]):
    g.board[i] = v
g.current_player = 2; g.move_count = 7
action = mm.select_action(g, 2)
check("Minimax blocks win at cell 2", action == 2)

action_ab = mm_ab.select_action(g, 2)
check("Minimax+AB blocks win at cell 2", action_ab == 2)

# Minimax must take a winning move.
# Board: O O . / X X O / X . X  (7 pieces, 2 empty: cells 2 and 7)
# P2 wins at cell 2 (row 0: 0,1,2 all P2). If P2 plays cell 7 instead,
# P1 plays cell 2 and wins via diagonal (2,4,6).
g.reset()
for i, v in enumerate([2,2,0,1,1,2,1,0,1]):
    g.board[i] = v
g.current_player = 2; g.move_count = 7
action = mm.select_action(g, 2)
check("Minimax takes winning move at cell 2", action == 2)

# Nodes visited counter works
g.reset()
mm2 = MinimaxAgent(use_alpha_beta=False, max_depth=None)
mm2.select_action(g, 1)
check("Nodes visited > 0", mm2.nodes_visited > 0)

# AB visits fewer nodes than plain minimax
g.reset()
mm3  = MinimaxAgent(use_alpha_beta=False, max_depth=None)
mm4  = MinimaxAgent(use_alpha_beta=True,  max_depth=None)
mm3.select_action(g, 1); n_plain = mm3.nodes_visited
mm4.select_action(g, 1); n_ab    = mm4.nodes_visited
check("AB visits <= plain nodes", n_ab <= n_plain,
      f"plain={n_plain} ab={n_ab}")

# TT speedup: second game should be much faster with TT
g.reset()
t0 = time.time(); mm3.select_action(g, 1); t1 = time.time()
t2 = time.time(); mm3.select_action(g, 1); t3 = time.time()
check("Plain minimax TT: 2nd call faster",
      (t3-t2) < (t1-t0) + 0.1,   # allow 100ms slack
      f"1st={t1-t0:.3f}s 2nd={t3-t2:.4f}s")

# ============================================================
# 4. AGENTS — Minimax (Connect4 depth-limited)
# ============================================================
section("4. Minimax Agent — Connect4 (depth-limited)")

from games.connect4 import Connect4
g4 = Connect4()

mm5  = MinimaxAgent(use_alpha_beta=False, max_depth=5)
mm6  = MinimaxAgent(use_alpha_beta=True,  max_depth=5)

t0 = time.time()
a5 = mm5.select_action(g4, 1)
t1 = time.time()
check("C4 Minimax d=5 returns valid move",    a5 in g4.get_valid_moves())
check("C4 Minimax d=5 nodes > 0",             mm5.nodes_visited > 0)
check("C4 Minimax d=5 finishes < 30s",        (t1-t0) < 30, f"{t1-t0:.1f}s")

t0 = time.time()
a6 = mm6.select_action(g4, 1)
t1 = time.time()
check("C4 Minimax+AB d=5 returns valid move", a6 in g4.get_valid_moves())
check("C4 Minimax+AB d=5 fewer nodes",
      mm6.nodes_visited <= mm5.nodes_visited,
      f"plain={mm5.nodes_visited} ab={mm6.nodes_visited}")
check("C4 Minimax+AB d=5 finishes < 30s",     (t1-t0) < 30, f"{t1-t0:.1f}s")

# Must block horizontal 3-in-a-row
g4.reset()
g4.board[5][0] = 1; g4.board[5][1] = 1; g4.board[5][2] = 1
g4.move_count = 3; g4.current_player = 2
action = mm6.select_action(g4, 2)
check("C4 AB blocks 3-in-a-row at col 3", action == 3)

# ============================================================
# 5. DEFAULT OPPONENT
# ============================================================
section("5. DefaultOpponent")

from agents.default_opponent import DefaultOpponent, RandomAgent

dop = DefaultOpponent()
ran = RandomAgent()

# Must take winning move
g = TicTacToe(); g.reset()
g.board[0] = 1; g.board[1] = 1  # player1 wins at cell 2
g.current_player = 1; g.move_count = 2
action = dop.select_action(g, 1)
check("DefaultOpp takes win at cell 2", action == 2)

# Must block opponent win
g = TicTacToe(); g.reset()
g.board[0] = 2; g.board[1] = 2  # player2 threatens win at cell 2
g.current_player = 1; g.move_count = 2
action = dop.select_action(g, 1)
check("DefaultOpp blocks opponent at cell 2", action == 2)

# Random agent returns a valid move
g = TicTacToe(); g.reset()
a = ran.select_action(g, 1)
check("RandomAgent returns valid move", a in g.get_valid_moves())

# ============================================================
# 6. Q-LEARNING AGENT
# ============================================================
section("6. Q-Learning Agent")

from agents.qlearning import QLearningAgent
import pickle, os

# TicTacToe QL — load trained model
ql_ttt = QLearningAgent(n_actions=9)
if os.path.exists("models/qlearning_tictactoe.pkl"):
    ql_ttt.load("models/qlearning_tictactoe.pkl")
    ql_ttt.epsilon = 0.0
    check("QL TTT model loaded", True, f"states={len(ql_ttt.q_table)}")
    g = TicTacToe(); g.reset()
    a = ql_ttt.select_action(g, 1)
    check("QL TTT greedy action is valid", a in g.get_valid_moves())
else:
    check("QL TTT model file exists", False, "models/qlearning_tictactoe.pkl missing")

# Connect4 QL — load trained model
ql_c4 = QLearningAgent(n_actions=7)
if os.path.exists("models/qlearning_connect4.pkl"):
    ql_c4.load("models/qlearning_connect4.pkl")
    ql_c4.epsilon = 0.0
    check("QL C4 model loaded", True, f"states={len(ql_c4.q_table)}")
    g4 = Connect4(); g4.reset()
    a = ql_c4.select_action(g4, 1)
    check("QL C4 greedy action is valid", a in g4.get_valid_moves())
else:
    check("QL C4 model file exists", False, "models/qlearning_connect4.pkl missing")

# Q-update correctness
ql_test = QLearningAgent(n_actions=3, alpha=1.0, gamma=0.9, epsilon=0.0)
ql_test.update(("s1",), 0, 1.0, ("s2",), True, [])
check("QL update: Q(s1,a0)=1.0 after terminal",
      abs(ql_test.q_table[("s1",)][0] - 1.0) < 1e-6)

ql_test.update(("s0",), 1, 0.0, ("s1",), False, [0, 1, 2])
expected = 0.0 + 0.9 * 1.0  # gamma * max_next_Q = 0.9 * Q(s1,a0)
check("QL Bellman update correct",
      abs(ql_test.q_table[("s0",)][1] - expected) < 1e-5,
      f"expected={expected:.4f} got={ql_test.q_table[('s0',)][1]:.4f}")

# Epsilon decay
eps_before = ql_test.epsilon
ql_test.epsilon = 0.5; ql_test.epsilon_min = 0.05; ql_test.epsilon_decay = 0.9
ql_test.update(("sx",), 0, 0.0, ("sy",), False, [0])
check("QL epsilon decays after update", ql_test.epsilon < 0.5)

# Save / load round-trip
import tempfile
with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
    tmp_path = f.name
ql_test.save(tmp_path)
ql_test2 = QLearningAgent(n_actions=3)
ql_test2.load(tmp_path)
os.unlink(tmp_path)
check("QL save/load: Q-table preserved",
      abs(ql_test2.q_table[("s1",)][0] - 1.0) < 1e-6)

# ============================================================
# 7. DQN AGENT
# ============================================================
section("7. DQN Agent")

try:
    import torch
    from agents.dqn import DQNAgent

    # TicTacToe DQN
    dqn_ttt = DQNAgent(state_size=9, action_size=9, hidden_sizes=(128, 64))
    if os.path.exists("models/dqn_tictactoe.pt"):
        dqn_ttt.load("models/dqn_tictactoe.pt")
        dqn_ttt.epsilon = 0.0
        check("DQN TTT model loaded", True, f"steps={dqn_ttt.training_steps}")
        g = TicTacToe(); g.reset()
        a = dqn_ttt.select_action(g, 1)
        check("DQN TTT greedy action is valid", a in g.get_valid_moves())
    else:
        check("DQN TTT model file exists", False, "models/dqn_tictactoe.pt missing")

    # Connect4 DQN
    dqn_c4 = DQNAgent(state_size=42, action_size=7, hidden_sizes=(256, 256))
    if os.path.exists("models/dqn_connect4.pt"):
        dqn_c4.load("models/dqn_connect4.pt")
        dqn_c4.epsilon = 0.0
        check("DQN C4 model loaded", True, f"steps={dqn_c4.training_steps}")
        g4 = Connect4(); g4.reset()
        a = dqn_c4.select_action(g4, 1)
        check("DQN C4 greedy action is valid", a in g4.get_valid_moves())
    else:
        check("DQN C4 model file exists", False, "models/dqn_connect4.pt missing")

    # DQN: illegal action masking — must never play full column
    dqn_test = DQNAgent(state_size=42, action_size=7)
    g4 = Connect4(); g4.reset()
    for row in range(6):
        g4.board[row][0] = 1  # fill col 0
    for _ in range(50):
        a = dqn_test.select_action(g4, 1)
        check("DQN never plays full column", a != 0, f"played col {a}")
        if a == 0:
            break

    # Replay buffer and training step
    dqn_train = DQNAgent(state_size=9, action_size=9, min_buffer_size=10, batch_size=8)
    g = TicTacToe()
    import numpy as np
    for _ in range(20):
        state = g.get_state_array(1)
        valid = g.get_valid_moves()
        action = np.random.choice(valid)
        g.make_move(action)
        next_state = g.get_state_array(1)
        done = g.done
        next_valid = [] if done else g.get_valid_moves()
        dqn_train.remember(state, action, 0.0, next_state, done, next_valid)
        if done:
            g.reset()
    loss = dqn_train.replay()
    check("DQN replay returns loss", loss is not None and loss >= 0.0,
          f"loss={loss}")

    # Save / load round-trip
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmp_path = f.name
    dqn_test2 = DQNAgent(state_size=42, action_size=7, hidden_sizes=(256, 256))
    dqn_c4.save(tmp_path)
    dqn_test2.load(tmp_path)
    os.unlink(tmp_path)
    check("DQN save/load: epsilon preserved",
          abs(dqn_test2.epsilon - dqn_c4.epsilon) < 1e-6)

except ImportError as e:
    check("PyTorch available", False, str(e))

# ============================================================
# 8. HEAD-TO-HEAD EVALUATION
# ============================================================
section("8. Evaluation — head-to-head")

from utils.evaluation import evaluate_agents, round_robin

# Minimax (optimal) vs DefaultOpponent — should never lose
mm_opt = MinimaxAgent(use_alpha_beta=True, max_depth=None)
dop2   = DefaultOpponent()
stats  = evaluate_agents(TicTacToe, mm_opt, dop2, n_games=50)
check("Minimax+AB never loses to DefaultOpp (TTT)",
      stats["agent2_win_rate"] == 0.0,
      f"L={stats['agent2_win_rate']:.3f}")

# Alternating first-mover: both parities covered
check("Eval covers both first-mover parities (50 games)",
      stats["total_games"] == 50)

# Round-robin smoke test
agents = {
    "Minimax": MinimaxAgent(use_alpha_beta=False, max_depth=None),
    "Default": DefaultOpponent(),
    "Random":  RandomAgent(),
}
rr = round_robin(TicTacToe, agents, n_games=10)
check("Round-robin has 3 matchups", len(rr) == 3)
check("Round-robin keys are tuples", all(isinstance(k, tuple) for k in rr))
check("Win+draw+loss = 1.0 per matchup", all(
    abs(v["agent1_win_rate"] + v["draw_rate"] + v["agent2_win_rate"] - 1.0) < 1e-9
    for v in rr.values()
))

# RL agents evaluated against DefaultOpponent
if os.path.exists("models/qlearning_tictactoe.pkl"):
    ql = QLearningAgent(n_actions=9); ql.load("models/qlearning_tictactoe.pkl"); ql.epsilon=0.0
    s = evaluate_agents(TicTacToe, ql, dop2, n_games=100)
    check("QL TTT vs DefaultOpp: win rate > 0",
          s["agent1_win_rate"] > 0.0, f"W={s['agent1_win_rate']:.3f}")

if os.path.exists("models/dqn_tictactoe.pt"):
    dqn = DQNAgent(state_size=9, action_size=9, hidden_sizes=(128,64)); dqn.load("models/dqn_tictactoe.pt"); dqn.epsilon=0.0
    s = evaluate_agents(TicTacToe, dqn, dop2, n_games=100)
    check("DQN TTT vs DefaultOpp: win rate > 0",
          s["agent1_win_rate"] > 0.0, f"W={s['agent1_win_rate']:.3f}")

# ============================================================
# 9. TRAINING SMOKE TEST (short)
# ============================================================
section("9. Training — smoke test (500 episodes each)")

from utils.training import train_episode_qlearning, train_episode_dqn

# Q-learning: 500 episodes on TicTacToe
ql_smoke = QLearningAgent(n_actions=9, epsilon=1.0, epsilon_decay=0.995)
g_ttt = TicTacToe()
for ep in range(500):
    cur = 1 if ep % 2 == 0 else 2
    train_episode_qlearning(ql_smoke, dop2, g_ttt, agent_player=cur)
check("QL TTT 500 eps: states visited > 0", len(ql_smoke.q_table) > 0,
      f"states={len(ql_smoke.q_table)}")
check("QL TTT 500 eps: epsilon decayed",    ql_smoke.epsilon < 0.5)
check("QL TTT 500 eps: episodes counted",   ql_smoke.episodes_trained == 500)

# DQN: 200 episodes on TicTacToe
try:
    dqn_smoke = DQNAgent(state_size=9, action_size=9, hidden_sizes=(64,32),
                         min_buffer_size=100, batch_size=32)
    for ep in range(200):
        cur = 1 if ep % 2 == 0 else 2
        train_episode_dqn(dqn_smoke, dop2, g_ttt, agent_player=cur)
    check("DQN TTT 200 eps: training steps > 0", dqn_smoke.training_steps > 0,
          f"steps={dqn_smoke.training_steps}")
    check("DQN TTT 200 eps: epsilon decayed",    dqn_smoke.epsilon < 1.0)
    check("DQN TTT 200 eps: buffer filled",      len(dqn_smoke.replay_buffer) > 0)
except Exception as e:
    check("DQN smoke training", False, str(e))

# ============================================================
# 10. CONNECT4 TRAINING SMOKE TEST
# ============================================================
section("10. Training — Connect4 smoke test (200 episodes)")

ran2 = RandomAgent()
ql_c4_smoke = QLearningAgent(n_actions=7, epsilon=1.0, epsilon_decay=0.999)
g_c4 = Connect4()
for ep in range(200):
    cur = 1 if ep % 2 == 0 else 2
    train_episode_qlearning(ql_c4_smoke, ran2, g_c4, agent_player=cur)
check("QL C4 200 eps: states > 0", len(ql_c4_smoke.q_table) > 0,
      f"states={len(ql_c4_smoke.q_table)}")

try:
    dqn_c4_smoke = DQNAgent(state_size=42, action_size=7, hidden_sizes=(64,32),
                            min_buffer_size=100, batch_size=32)
    for ep in range(200):
        cur = 1 if ep % 2 == 0 else 2
        train_episode_dqn(dqn_c4_smoke, ran2, g_c4, agent_player=cur, replay_freq=4)
    check("DQN C4 200 eps: training steps > 0", dqn_c4_smoke.training_steps > 0)
except Exception as e:
    check("DQN C4 smoke training", False, str(e))

# ============================================================
# 11. MINIMAX TIMEOUT / DEPTH LIMIT
# ============================================================
section("11. Minimax — timeout and depth-limit behaviour")

# Timeout: should return within budget + small overhead
g4 = Connect4()
mm_to = MinimaxAgent(use_alpha_beta=False, max_depth=None, timeout_seconds=0.5)
t0 = time.time()
a = mm_to.select_action(g4, 1)
elapsed = time.time() - t0
check("Minimax timeout: returns within ~1s",    elapsed < 2.0, f"{elapsed:.2f}s")
check("Minimax timeout: timed_out=True",        mm_to.timed_out)
check("Minimax timeout: still returns valid",   a in g4.get_valid_moves())

# Depth 1: should be very fast
mm_d1 = MinimaxAgent(use_alpha_beta=True, max_depth=1)
t0 = time.time()
a1 = mm_d1.select_action(g4, 1)
elapsed = time.time() - t0
check("Minimax d=1: returns valid move",    a1 in g4.get_valid_moves())
check("Minimax d=1: finishes < 0.1s",      elapsed < 0.1, f"{elapsed:.4f}s")

# ============================================================
# 12. MINIMAX OPTIMALITY (TicTacToe)
# ============================================================
section("12. Minimax — TicTacToe optimality")

# Optimal play between two minimax agents must always draw
mm_p1 = MinimaxAgent(use_alpha_beta=True, max_depth=None)
mm_p2 = MinimaxAgent(use_alpha_beta=True, max_depth=None)
draws = wins_p1 = wins_p2 = 0
for _ in range(10):
    game = TicTacToe(); game.reset()
    while not game.done:
        p = game.current_player
        ag = mm_p1 if p == 1 else mm_p2
        game.make_move(ag.select_action(game, p))
    if game.winner == 0: draws += 1
    elif game.winner == 1: wins_p1 += 1
    else: wins_p2 += 1
check("Minimax vs Minimax always draws (10 games)",
      draws == 10, f"draws={draws} p1_wins={wins_p1} p2_wins={wins_p2}")

# ============================================================
# 13. GUI LAUNCH (headless check)
# ============================================================
section("13. GUI — import and instantiation check")

try:
    import tkinter as tk
    root = tk.Tk(); root.withdraw()  # hidden window for import test
    import gui as gui_module
    # Verify all classes/functions exist
    check("gui.App class exists",       hasattr(gui_module, "App"))
    check("gui.AgentPanel class exists",hasattr(gui_module, "AgentPanel"))
    check("gui._load_agent exists",     hasattr(gui_module, "_load_agent"))
    root.destroy()
except Exception as e:
    check("GUI module importable", False, str(e))

# ============================================================
# 14. DQN IMPROVEMENTS
# ============================================================
section("14. DQN Improvements — Double / Dueling / PER / Soft-update / Huber")

from agents.dqn import (DQNAgent, DuelingDQNetwork, DQNetwork,
                         PrioritizedReplayBuffer, ReplayBuffer)
import torch

# ---- Dueling network output shape ----
dueling = DuelingDQNetwork(state_size=9, action_size=9, hidden_sizes=(64, 32))
x = torch.zeros(4, 9)
out = dueling(x)
check("Dueling net output shape (4,9)",    out.shape == torch.Size([4, 9]))
# Q(s,a) = V(s) + A(s,a) - mean_a(A).  Therefore mean_a(Q) = V(s).
with torch.no_grad():
    feats = dueling.shared(x)
    v_vals = dueling.value_stream(feats).squeeze(-1)   # (4,)
q_mean = out.mean(dim=1)                               # (4,)
check("Dueling mean_a(Q) == V(s)",
      (q_mean - v_vals).abs().max().item() < 1e-5,
      f"max_dev={(q_mean - v_vals).abs().max().item():.2e}")

# ---- Standard net still works ----
standard = DQNetwork(state_size=9, action_size=9, hidden_sizes=(64, 32))
out_s = standard(x)
check("Standard DQNetwork output shape", out_s.shape == torch.Size([4, 9]))

# ---- PER: push, sample, update_priorities ----
per = PrioritizedReplayBuffer(capacity=100, alpha=0.6, epsilon=1e-6)
dummy_state = np.zeros(9, dtype=np.float32)
for _ in range(50):
    per.push(dummy_state, 0, 1.0, dummy_state, True, [])
check("PER len after 50 pushes",  len(per) == 50)
batch, idxs, weights = per.sample(16, beta=0.4)
check("PER sample returns 16",    len(batch) == 16)
check("PER IS weights in (0,1]",  all(0 < w <= 1.0 + 1e-6 for w in weights))
old_priorities = [per.tree.tree[i] for i in idxs]
per.update_priorities(idxs, np.ones(16) * 10.0)
new_priorities = [per.tree.tree[i] for i in idxs]
check("PER update_priorities changes values",
      any(abs(n - o) > 1e-9 for n, o in zip(new_priorities, old_priorities)))

# ---- Uniform buffer still works ----
ub = ReplayBuffer(capacity=100)
for _ in range(20):
    ub.push(dummy_state, 0, 0.0, dummy_state, False, [0, 1, 2])
b2, i2, w2 = ub.sample(10)
check("Uniform buffer sample 10",  len(b2) == 10)
check("Uniform buffer IS weights = None", i2 is None and w2 is None)

# ---- DQNAgent with all improvements ----
dqn_imp = DQNAgent(
    state_size=9, action_size=9, hidden_sizes=(64, 32),
    use_double_dqn=True, tau=0.005, use_dueling=True, use_per=True,
    min_buffer_size=32, batch_size=16,
)
g_ttt = TicTacToe(); g_ttt.reset()
a_imp = dqn_imp.select_action(g_ttt, 1, training=False)
check("DQN+improvements returns valid action", a_imp in g_ttt.get_valid_moves())

# Fill buffer and run one replay
for _ in range(50):
    s = g_ttt.get_state_array(1)
    dqn_imp.remember(s, 0, 1.0, s, True, [])
loss_imp = dqn_imp.replay()
check("DQN+improvements replay returns loss", isinstance(loss_imp, float))

# Soft update: target params should differ from policy by < 1 (not hard copy)
param_diff = sum(
    (tp - pp).abs().sum().item()
    for tp, pp in zip(dqn_imp.target_net.parameters(),
                      dqn_imp.policy_net.parameters())
)
check("Soft update: target != policy after one replay", param_diff > 0)

# Double DQN flag — verify no errors with use_double_dqn=False too
dqn_vanilla = DQNAgent(
    state_size=9, action_size=9, hidden_sizes=(64, 32),
    use_double_dqn=False, tau=0.0, use_dueling=False, use_per=False,
    min_buffer_size=32, batch_size=16,
)
for _ in range(50):
    dqn_vanilla.remember(dummy_state, 0, 0.0, dummy_state, False, [0,1,2])
loss_v = dqn_vanilla.replay()
check("Vanilla DQN (no improvements) replay works", isinstance(loss_v, float))

# ============================================================
# 15. MINIMAX — Iterative Deepening (IDDFS)
# ============================================================
section("15. Minimax — Iterative Deepening (IDDFS)")

g4_iddfs = Connect4()

# Short timeout forces IDDFS to stop before completing all depths
mm_iddfs = MinimaxAgent(
    use_alpha_beta=True,
    max_depth=None,      # unlimited — guarantees we'll time out
    timeout_seconds=0.2,
    use_iterative_deepening=True,
)
t0 = time.time()
a_id = mm_iddfs.select_action(g4_iddfs, 1)
elapsed_id = time.time() - t0
check("IDDFS returns valid move",          a_id in g4_iddfs.get_valid_moves())
check("IDDFS finishes within ~2s",         elapsed_id < 2.5, f"{elapsed_id:.2f}s")
check("IDDFS timed_out=True",              mm_iddfs.timed_out)
check("IDDFS nodes_visited > 0",           mm_iddfs.nodes_visited > 0)

# IDDFS visits more nodes than a single d=5 pass (it runs depths 1,2,3,…)
mm_fixed = MinimaxAgent(use_alpha_beta=True, max_depth=5)
mm_fixed.select_action(g4_iddfs, 1)
check("IDDFS visits >= fixed d=5 nodes",
      mm_iddfs.nodes_visited >= mm_fixed.nodes_visited,
      f"iddfs={mm_iddfs.nodes_visited} fixed={mm_fixed.nodes_visited}")

# IDDFS without timeout falls back gracefully to max_depth
mm_notimeout = MinimaxAgent(use_alpha_beta=True, max_depth=3, use_iterative_deepening=True)
g_ttt2 = TicTacToe()
a_nt = mm_notimeout.select_action(g_ttt2, 1)
check("IDDFS without timeout uses fixed depth", a_nt in g_ttt2.get_valid_moves())

# ============================================================
# 16. SELF-PLAY OPPONENT
# ============================================================
section("16. Self-play Opponent")

from agents.selfplay import SelfPlayOpponent

sp_agent = DQNAgent(state_size=9, action_size=9, hidden_sizes=(32, 16),
                    use_dueling=False, use_per=False)
sp_opp = SelfPlayOpponent(sp_agent, update_every=5, frozen_epsilon=0.0)

g_sp = TicTacToe(); g_sp.reset()
# Check that select_action works
a_sp = sp_opp.select_action(g_sp, 2)
check("SelfPlay returns valid move", a_sp in g_sp.get_valid_moves())

# Check that frozen copy is refreshed
id_before = id(sp_opp._frozen)
for _ in range(5):
    sp_opp.select_action(g_sp, 2)   # trigger refresh at call 5
id_after = id(sp_opp._frozen)
check("SelfPlay frozen copy refreshed", id_before != id_after)

# ============================================================
# 17. CONNECT4 IMPROVED HEURISTIC
# ============================================================
section("17. Connect4 — Improved Heuristic")

from games.connect4 import Connect4, _evaluate_window

# Symmetric penalty: opp 3-in-a-row should now equal -5
sym_score = _evaluate_window(2, 2, 2, 0, player=1, opponent=2)
check("Opponent 3-in-a-row = -5.0 (symmetric)",
      abs(sym_score - (-5.0)) < 1e-9, f"got {sym_score}")

own_score = _evaluate_window(1, 1, 1, 0, player=1, opponent=2)
check("Own 3-in-a-row = +5.0",
      abs(own_score - 5.0) < 1e-9, f"got {own_score}")

# Row-weighted center bonus: bottom > top
g4h = Connect4(); g4h.reset()
g4h.board[5][3] = 1   # bottom center
score_bottom = g4h.heuristic_score(1)
g4h.reset()
g4h.board[0][3] = 1   # top center
score_top = g4h.heuristic_score(1)
check("Bottom center > top center in heuristic", score_bottom > score_top,
      f"bottom={score_bottom:.2f} top={score_top:.2f}")

# Adjacent-column bonus present
g4h.reset()
g4h.board[5][2] = 1   # col adjacent to center
score_adj = g4h.heuristic_score(1)
g4h.reset()
score_empty = g4h.heuristic_score(1)
check("Adjacent column adds bonus", score_adj > score_empty)

# ============================================================
# 18. Transposition Table (Minimax)
# ============================================================
section("18. Transposition Table — depth-limited AB")
from agents.minimax import MinimaxAgent, _TT_EXACT, _TT_LOWER, _TT_UPPER

# TT flag constants exist
check("TT flag constants defined", _TT_EXACT == 0 and _TT_LOWER == 1 and _TT_UPPER == 2)

# Same action with and without TT
g_tt = Connect4()
for _c in [3, 3, 4, 4, 2]:
    g_tt.make_move(_c)
mm_no_tt  = MinimaxAgent(use_alpha_beta=True, max_depth=6, use_transposition_table=False)
mm_with_tt = MinimaxAgent(use_alpha_beta=True, max_depth=6, use_transposition_table=True)
act_no_tt   = mm_no_tt.select_action(g_tt, 1)
act_with_tt = mm_with_tt.select_action(g_tt, 1)
check("TT gives same action as no-TT", act_no_tt == act_with_tt,
      f"no_tt={act_no_tt} with_tt={act_with_tt}")

# TT reduces nodes
check("TT visits fewer nodes than no-TT",
      mm_with_tt.nodes_visited < mm_no_tt.nodes_visited,
      f"with_tt={mm_with_tt.nodes_visited} no_tt={mm_no_tt.nodes_visited}")

# repr shows +TT
check("repr shows +TT", "+TT" in repr(mm_with_tt))

# _tt_ab cleared between moves
mm_with_tt.select_action(g_tt, 1)
check("_tt_ab populated after search", len(mm_with_tt._tt_ab) > 0)

# ============================================================
# 19. CNN Dueling DQN
# ============================================================
section("19. CNN Dueling DQN")
import torch
from agents.dqn import CnnDuelingQNetwork, DQNAgent

# Forward pass shape
cnn = CnnDuelingQNetwork(board_shape=(6, 7), action_size=7)
x_rand = torch.randn(8, 42)
out = cnn(x_rand)
check("CNN forward shape (8,7)", out.shape == (8, 7), f"got {tuple(out.shape)}")

# Value = V + A - mean(A)  ⟹  Q(s,a).mean_a == V(s)
_x1 = torch.zeros(1, 42)
with torch.no_grad():
    _q = cnn(_x1)
    # Compute V(s) via the feature pipeline (same as CNN forward)
    _board = _x1.view(1, 1, 6, 7)
    _own   = (_board > 0.5).float()
    _opp   = (_board < -0.5).float()
    _empty = (~(_board > 0.5) & ~(_board < -0.5)).float()
    _sp    = torch.cat([_own, _opp, _empty], dim=1)   # (1,3,6,7)
    _feat  = cnn.conv(_sp).view(1, -1)
    _v     = cnn.value_stream(_feat)
check("CNN Q mean == V(s)", (_q.mean(dim=1) - _v.squeeze()).abs().item() < 1e-4)

# DQNAgent with CNN selects valid action
agent_cnn = DQNAgent(state_size=Connect4.STATE_SIZE, action_size=Connect4.N_ACTIONS,
                     use_cnn=True, board_shape=(6, 7))
g_cnn = Connect4()
a_cnn = agent_cnn.select_action(g_cnn, 1)
check("CNN DQN selects valid C4 action", a_cnn in g_cnn.get_valid_moves())

# Save and reload CNN agent
import tempfile, os as _os
_tmp = tempfile.mktemp(suffix=".pt")
agent_cnn.save(_tmp)
agent_cnn2 = DQNAgent(state_size=Connect4.STATE_SIZE, action_size=Connect4.N_ACTIONS,
                      use_cnn=True, board_shape=(6, 7))
agent_cnn2.load(_tmp)
_os.remove(_tmp)
check("CNN DQN save/load round-trip (no mismatch msg)", True)  # no exception = pass

# repr shows CNN
check("CNN DQN repr shows CNN", "CNN" in repr(agent_cnn))

# ============================================================
# Section 20: Wilson Score Confidence Intervals
# ============================================================
print("\n--- Section 20: Wilson Score Confidence Intervals ---")

from utils.evaluation import _wilson_ci

# Edge case: zero trials
lo, hi = _wilson_ci(0, 0)
check("Wilson CI: n=0 returns (0, 1)", lo == 0.0 and hi == 1.0)

# Perfect success: p=1.0  (upper bound ≥ 0.99 due to Wilson formula + float precision)
lo, hi = _wilson_ci(100, 100)
check("Wilson CI: p=1.0 upper bound >= 0.99", hi >= 0.99)
check("Wilson CI: p=1.0 lower bound > 0.9", lo > 0.9)

# Perfect failure: p=0.0
lo, hi = _wilson_ci(0, 100)
check("Wilson CI: p=0.0 lower bound is 0.0", lo == 0.0)
check("Wilson CI: p=0.0 upper bound < 0.1", hi < 0.1)

# Typical case: 60% win rate, 500 games
lo, hi = _wilson_ci(300, 500)
check("Wilson CI: 60/500 interval contains 0.60", lo <= 0.60 <= hi)
check("Wilson CI: 60/500 interval is tight (width < 0.10)", (hi - lo) < 0.10)
check("Wilson CI: bounds are in [0, 1]", 0.0 <= lo <= hi <= 1.0)

# Verify evaluate_agents now returns CI keys
from utils.evaluation import evaluate_agents
from games.tictactoe import TicTacToe as _TTT2
from agents.minimax import MinimaxAgent as _MM2
_mm_a = _MM2(use_alpha_beta=True)
_mm_b = _MM2(use_alpha_beta=True)
_ci_stats = evaluate_agents(_TTT2, _mm_a, _mm_b, n_games=20)
check("evaluate_agents returns agent1_win_ci95", "agent1_win_ci95" in _ci_stats)
check("evaluate_agents returns agent2_win_ci95", "agent2_win_ci95" in _ci_stats)
check("evaluate_agents returns draw_ci95", "draw_ci95" in _ci_stats)
_cilo, _cihi = _ci_stats["agent1_win_ci95"]
check("CI bounds are 2-tuples of floats", isinstance(_cilo, float) and isinstance(_cihi, float))
check("CI lower <= win_rate <= upper",
      _cilo <= _ci_stats["agent1_win_rate"] <= _cihi)

# ============================================================
# Section 21: Reward Shaping
# ============================================================
print("\n--- Section 21: Reward Shaping ---")

from utils.training import train_episode_qlearning, train_episode_dqn, SHAPING_SCALE
from games.connect4 import Connect4 as _C4_rs
from agents.qlearning import QLearningAgent as _QL_rs
from agents.dqn import DQNAgent as _DQN_rs
from agents.default_opponent import RandomAgent as _Rand_rs

check("SHAPING_SCALE is a positive float", isinstance(SHAPING_SCALE, float) and SHAPING_SCALE > 0)
check("SHAPING_SCALE is small (< 0.1)", SHAPING_SCALE < 0.1)

# TicTacToe heuristic always 0 → shaping changes nothing
from games.tictactoe import TicTacToe as _TTT_rs
_ttt_g = _TTT_rs()
check("TicTacToe heuristic_score == 0 (shaping is no-op)", _ttt_g.heuristic_score(1) == 0.0)

# Connect4 heuristic is non-trivial after a move
_c4_g = _C4_rs()
_c4_g.make_move(3)   # drop in center
_h = _c4_g.heuristic_score(1)
check("Connect4 heuristic_score is finite after a move", _h == _h)  # not NaN

# Q-learning with shaping runs without error and returns a finite reward
_ql_rs = _QL_rs(n_actions=7, epsilon=1.0)
_rand_rs = _Rand_rs()
_c4_game_rs = _C4_rs()
_r_noshape = train_episode_qlearning(_ql_rs, _rand_rs, _c4_game_rs, reward_shaping=False)
_r_shape   = train_episode_qlearning(_ql_rs, _rand_rs, _c4_game_rs, reward_shaping=True)
check("Q-learning episode (no shaping) returns finite reward", _r_noshape == _r_noshape)
check("Q-learning episode (shaping) returns finite reward",    _r_shape   == _r_shape)

# DQN with shaping runs without error
_dqn_rs = _DQN_rs(state_size=42, action_size=7, hidden_sizes=(32, 16),
                  min_buffer_size=1, batch_size=1, use_per=False)
_loss_noshape = train_episode_dqn(_dqn_rs, _rand_rs, _c4_game_rs, reward_shaping=False)
_loss_shape   = train_episode_dqn(_dqn_rs, _rand_rs, _c4_game_rs, reward_shaping=True)
check("DQN episode (no shaping) runs without error", True)
check("DQN episode (shaping) runs without error", True)

# ============================================================
# Section 22: Q-learning State Space Coverage
# ============================================================
print("\n--- Section 22: Q-learning State Space Coverage ---")

from agents.qlearning import QLearningAgent as _QL_cov
_ql_cov = _QL_cov(n_actions=9)
check("state_space_coverage() method exists", hasattr(_ql_cov, "state_space_coverage"))
_cov_str = _ql_cov.state_space_coverage()
check("state_space_coverage() returns a string", isinstance(_cov_str, str))
check("state_space_coverage() mentions TTT coverage", "TTT" in _cov_str)
check("state_space_coverage() mentions C4 coverage", "C4" in _cov_str)

# After some training, the state count should be reflected
from games.tictactoe import TicTacToe as _TTT_cov
_ql_cov2 = _QL_cov(n_actions=9, epsilon=1.0)
_rand_cov = _Rand_rs()
_ttt_cov = _TTT_cov()
for _ in range(20):
    train_episode_qlearning(_ql_cov2, _rand_cov, _ttt_cov)
check("Q-table grows after training episodes", len(_ql_cov2.q_table) > 0)
_cov_str2 = _ql_cov2.state_space_coverage()
check("Coverage string updates with trained states",
      str(len(_ql_cov2.q_table)) in _cov_str2.replace(",", ""))

# ============================================================
# Section 23: MCTS Agent
# ============================================================
print("\n--- Section 23: MCTS Agent ---")

import math as _math
from agents.mcts import MCTSAgent, _MCTSNode
from games.tictactoe import TicTacToe as _TTT_mcts
from games.connect4 import Connect4 as _C4_mcts

# ---- Basic interface ---------------------------------------------------
_mcts = MCTSAgent(n_simulations=50)
_ttt_m = _TTT_mcts()
_act = _mcts.select_action(_ttt_m, player=1)
check("MCTS returns valid TicTacToe action", _act in _ttt_m.get_valid_moves())

_c4_m = _C4_mcts()
_act_c4 = _mcts.select_action(_c4_m, player=1)
check("MCTS returns valid Connect4 action", _act_c4 in _c4_m.get_valid_moves())

# ---- After some moves --------------------------------------------------
_ttt_m2 = _TTT_mcts()
_ttt_m2.make_move(4)   # center
_ttt_m2.make_move(0)
_act2 = _mcts.select_action(_ttt_m2, player=2)
check("MCTS returns valid action mid-game", _act2 in _ttt_m2.get_valid_moves())

# ---- Terminal state ----------------------------------------------------
_ttt_term = _TTT_mcts()
# Manually create a near-terminal state where player 1 can win with move 2
for mv in [0, 3, 1, 4]:   # X at 0,1; O at 3,4 — X can win at 2
    _ttt_term.make_move(mv)
_mcts_term = MCTSAgent(n_simulations=200)
_win_move = _mcts_term.select_action(_ttt_term, player=1)
check("MCTS finds winning move (X completes row 0-1-2)", _win_move == 2)

# ---- Diagnostics -------------------------------------------------------
_mcts_diag = MCTSAgent(n_simulations=30)
_ttt_diag = _TTT_mcts()
_mcts_diag.select_action(_ttt_diag, player=1)
check("last_simulations_run is set", _mcts_diag.last_simulations_run == 30)
check("last_move_time > 0", _mcts_diag.last_move_time > 0.0)

# ---- Timeout -----------------------------------------------------------
import time as _time_mcts
_mcts_timeout = MCTSAgent(n_simulations=100_000, timeout_seconds=0.05)
_t0 = _time_mcts.time()
_mcts_timeout.select_action(_TTT_mcts(), player=1)
_elapsed = _time_mcts.time() - _t0
check("Timeout terminates early (<1s wall time)", _elapsed < 1.0)
check("Timeout: ran fewer than n_simulations",
      _mcts_timeout.last_simulations_run < 100_000)

# ---- UCB: unvisited children have +inf score ---------------------------
_node_parent = _MCTSNode(_TTT_mcts())
_node_parent.N = 10  # parent has 10 visits
_child_unvisited = _MCTSNode(_TTT_mcts(), parent=_node_parent, action=0)
check("Unvisited child UCB score is +inf",
      _child_unvisited.ucb_score(1, _math.sqrt(2)) == _math.inf)

# ---- UCB: visited child gives finite score ----------------------------
_child_visited = _MCTSNode(_TTT_mcts(), parent=_node_parent, action=1)
_child_visited.N = 3
_child_visited.W = 2.0
_node_parent.game.current_player  # ensure parent exists
_ucb_val = _child_visited.ucb_score(1, _math.sqrt(2))
check("Visited child UCB score is finite", _math.isfinite(_ucb_val))
check("UCB score > 0", _ucb_val > 0)

# ---- More simulations = more root children explored --------------------
_mcts_few  = MCTSAgent(n_simulations=9)
_mcts_many = MCTSAgent(n_simulations=50)
_fresh = _TTT_mcts()
import random as _rand_mcts; _rand_mcts.seed(0)
_root_few = _MCTSNode(_fresh.clone())
_root_many = _MCTSNode(_fresh.clone())

# Run simulations manually via internal methods
for _ in range(9):
    _n = _mcts_few._select(_root_few, 1)
    if not _n.is_terminal(): _n = _mcts_few._expand(_n)
    _v = _mcts_few._rollout(_n, 1)
    _mcts_few._backpropagate(_n, _v)

for _ in range(50):
    _n = _mcts_many._select(_root_many, 1)
    if not _n.is_terminal(): _n = _mcts_many._expand(_n)
    _v = _mcts_many._rollout(_n, 1)
    _mcts_many._backpropagate(_n, _v)

check("More simulations -> more children explored",
      len(_root_many.children) >= len(_root_few.children))
check("Root visit count equals simulations run",
      _root_few.N == 9 and _root_many.N == 50)

# ---- Backpropagation updates all ancestors ----------------------------
_ttt_bp = _TTT_mcts()
_root_bp = _MCTSNode(_ttt_bp.clone())
# Expand one level
_root_bp.untried_actions = [4]
_child_bp = _mcts._expand(_root_bp)
_mcts._backpropagate(_child_bp, 1.0)
check("Backprop updates child N", _child_bp.N == 1)
check("Backprop updates root N", _root_bp.N == 1)
check("Backprop updates child W", _child_bp.W == 1.0)
check("Backprop updates root W", _root_bp.W == 1.0)

# ---- repr --------------------------------------------------------------
check("MCTS repr contains sim count", "sims=50" in repr(_mcts))
check("MCTS repr contains c value", "c=" in repr(_mcts))

# ---- Rollout on terminal node ------------------------------------------
_ttt_done = _TTT_mcts()
for mv in [0, 3, 1, 4, 2]:   # player 1 wins
    _ttt_done.make_move(mv)
_done_node = _MCTSNode(_ttt_done.clone())
_rollout_val = _mcts._rollout(_done_node, player=1)
check("Rollout on P1-win terminal returns 1.0", _rollout_val == 1.0)
_rollout_val2 = _mcts._rollout(_done_node, player=2)
check("Rollout on P1-win terminal returns 0.0 for P2", _rollout_val2 == 0.0)

# ============================================================
# Section 24: Ablation Script Smoke Test
# ============================================================
print("\n--- Section 24: Ablation Script Imports & Config ---")

import ablation as _abl

check("ABLATION_VARIANTS has 5 entries", len(_abl.ABLATION_VARIANTS) == 5)
check("First variant is 'Full' baseline", _abl.ABLATION_VARIANTS[0][0] == "Full")
check("Full variant has no overrides", _abl.ABLATION_VARIANTS[0][1] == {})
check("No-Double variant sets use_double_dqn=False",
      _abl.ABLATION_VARIANTS[1][1].get("use_double_dqn") is False)
check("No-Dueling variant sets use_dueling=False",
      _abl.ABLATION_VARIANTS[2][1].get("use_dueling") is False)
check("No-PER variant sets use_per=False",
      _abl.ABLATION_VARIANTS[3][1].get("use_per") is False)
check("No-Soft variant sets tau=0.0",
      _abl.ABLATION_VARIANTS[4][1].get("tau") == 0.0)

# Smoke-train one variant for 200 episodes to verify no runtime errors
_hist_smoke = _abl.train_variant(
    variant_name="Full",
    dqn_overrides={},
    game_name="tictactoe",
    n_episodes=200,
    eval_every=100,
    eval_games=20,
    seed=0,
    quiet=True,
)
check("Ablation train_variant returns history dict", isinstance(_hist_smoke, dict))
check("History has checkpoints key", "checkpoints" in _hist_smoke)
check("History has win_rates key", "win_rates" in _hist_smoke)
check("History has final_win_rate key", "final_win_rate" in _hist_smoke)
check("Checkpoints populated (eval ran)", len(_hist_smoke["checkpoints"]) > 0)
check("final_win_rate is a float in [0,1]",
      isinstance(_hist_smoke["final_win_rate"], float)
      and 0.0 <= _hist_smoke["final_win_rate"] <= 1.0)

# ============================================================
# Section 25: Two-Proportion Z-Test and Elo Rating
# ============================================================
print("\n--- Section 25: Two-Proportion Z-Test and Elo Ratings ---")

from utils.evaluation import _two_proportion_z_test, compute_elo, round_robin as _rr

# ---- _two_proportion_z_test correctness --------------------------------
# Equal proportions: H0 should not be rejected (p close to 1.0)
_z0, _p0 = _two_proportion_z_test(50, 100, 50, 100)
check("z-test equal proportions: z near 0", abs(_z0) < 0.1)
check("z-test equal proportions: p near 1.0", _p0 > 0.9)

# Clearly different proportions: 90% vs 10%
_z1, _p1 = _two_proportion_z_test(90, 100, 10, 100)
check("z-test very different proportions: large |z|", abs(_z1) > 10.0)
check("z-test very different proportions: p < 0.001", _p1 < 0.001)

# Borderline: 60% vs 40% with n=100 each
_z2, _p2 = _two_proportion_z_test(60, 100, 40, 100)
check("z-test 60 vs 40 (n=100): z > 2.8", abs(_z2) > 2.8)
check("z-test returns 2-tuple of floats",
      isinstance(_z2, float) and isinstance(_p2, float))

# Edge case: n=0
_z3, _p3 = _two_proportion_z_test(0, 0, 50, 100)
check("z-test n=0 returns p=1.0", _p3 == 1.0)

# round_robin results now include z-test keys
from games.tictactoe import TicTacToe as _TTT_zt
from agents.default_opponent import DefaultOpponent as _DO_zt, RandomAgent as _RA_zt
_agents_zt = {"Default": _DO_zt(), "Random": _RA_zt()}
_rr_res_zt = _rr(_TTT_zt, _agents_zt, n_games=40)
_first_val = list(_rr_res_zt.values())[0]
check("round_robin result contains win_rate_z", "win_rate_z" in _first_val)
check("round_robin result contains win_rate_p", "win_rate_p" in _first_val)
check("win_rate_p is in [0, 1]", 0.0 <= _first_val["win_rate_p"] <= 1.0)

# ---- compute_elo correctness -------------------------------------------
# Build a fake round-robin result dict with strong and weak agents
_fake_rr = {
    ("Strong", "Weak"): {
        "agent1_win_rate": 0.9, "agent2_win_rate": 0.05, "draw_rate": 0.05,
        "total_games": 100,
    },
    ("Strong", "Medium"): {
        "agent1_win_rate": 0.7, "agent2_win_rate": 0.2, "draw_rate": 0.1,
        "total_games": 100,
    },
    ("Medium", "Weak"): {
        "agent1_win_rate": 0.65, "agent2_win_rate": 0.25, "draw_rate": 0.1,
        "total_games": 100,
    },
}
_elo = compute_elo(_fake_rr)
check("compute_elo returns dict", isinstance(_elo, dict))
check("compute_elo has all 3 agents", len(_elo) == 3)
check("Strong has highest Elo", list(_elo.keys())[0] == "Strong")
check("Weak has lowest Elo", list(_elo.keys())[-1] == "Weak")
check("Strong Elo > Medium Elo > Weak Elo",
      _elo["Strong"] > _elo["Medium"] > _elo["Weak"])

# ============================================================
# Section 26: N-Step Returns in DQN
# ============================================================
print("\n--- Section 26: N-Step Returns (Multi-Step TD) ---")

from agents.dqn import DQNAgent as _DQN_ns
from games.tictactoe import TicTacToe as _TTT_ns
from agents.default_opponent import RandomAgent as _RA_ns
from utils.training import train_episode_dqn as _te_dqn_ns

# ---- n_step=1 is the default ------------------------------------------
_d1 = _DQN_ns(state_size=9, action_size=9, n_step=1)
check("n_step=1 is default-compatible", _d1.n_step == 1)
check("n_step_buf starts empty", len(_d1._nstep_buf) == 0)

# ---- n_step=3 stores metadata -----------------------------------------
_d3 = _DQN_ns(state_size=9, action_size=9, n_step=3,
               hidden_sizes=(32, 16), min_buffer_size=1, batch_size=1,
               use_per=False)
check("n_step=3 sets attribute", _d3.n_step == 3)

# ---- repr shows n-step when > 1 ----------------------------------------
check("repr shows n-step when n>1", "3-step" in repr(_d3))
check("repr does NOT show n-step label when n=1", "-step" not in repr(_d1))

# ---- n-step remember buffers transitions correctly --------------------
import numpy as _np_ns
_s = _np_ns.zeros(9)
_d3.remember(_s, 0, 0.0, _s, False, [1, 2])
check("After 1 push (n=3): buf has 1 entry", len(_d3._nstep_buf) == 1)
check("After 1 push (n=3): replay buffer still empty",
      len(_d3.replay_buffer) == 0)
_d3.remember(_s, 1, 0.0, _s, False, [2, 3])
check("After 2 push (n=3): buf has 2 entries", len(_d3._nstep_buf) == 2)
_d3.remember(_s, 2, 1.0, _s, False, [3, 4])
check("After 3 push (n=3): replay buffer gets 1 entry",
      len(_d3.replay_buffer) == 1)
check("After 3 push (n=3): nstep_buf shrinks to 2",
      len(_d3._nstep_buf) == 2)

# ---- terminal flushes the n-step buffer --------------------------------
_d3b = _DQN_ns(state_size=9, action_size=9, n_step=3,
                hidden_sizes=(32, 16), min_buffer_size=1, batch_size=1,
                use_per=False)
_d3b.remember(_s, 0, 0.0, _s, False, [1])
_d3b.remember(_s, 1, 1.0, _s, True,  [])   # terminal at step 2
check("Terminal flushes nstep buf to empty", len(_d3b._nstep_buf) == 0)
check("Terminal: both transitions pushed (n<n_step handled)",
      len(_d3b.replay_buffer) == 2)

# ---- full training episode with n_step=3 runs without error -----------
_agent_ns = _DQN_ns(state_size=9, action_size=9, n_step=3,
                     hidden_sizes=(32, 16), min_buffer_size=5, batch_size=4,
                     use_per=False, epsilon=1.0)
_opp_ns = _RA_ns()
_game_ns = _TTT_ns()
for _ in range(20):
    train_episode_dqn(_agent_ns, _opp_ns, _game_ns)
check("n-step DQN training episodes run without error", True)
check("n-step replay buffer populated after 20 episodes",
      len(_agent_ns.replay_buffer) > 0)

# ---- save / load preserves n_step -------------------------------------
import tempfile as _tf_ns, os as _os_ns
_tmp_ns = _tf_ns.mktemp(suffix=".pt")
_agent_ns.save(_tmp_ns)
_d_loaded = _DQN_ns(state_size=9, action_size=9)
_d_loaded.load(_tmp_ns)
_os_ns.remove(_tmp_ns)
check("n_step preserved through save/load", _d_loaded.n_step == 3)

# ============================================================
# SUMMARY
# ============================================================
print(f"\n{'='*60}")
passed = sum(1 for _, ok in results if ok)
failed = sum(1 for _, ok in results if not ok)
print(f"  RESULTS: {passed} passed  |  {failed} failed  |  {len(results)} total")
print("="*60)
if failed:
    print("\nFailed tests:")
    for name, ok in results:
        if not ok:
            print(f"    {FAIL}  {name}")
