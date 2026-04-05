CS7IS2 Assignment 3 — TicTacToe & Connect4
==========================================
Minimax | Alpha-Beta | MCTS | Q-Learning | DQN (7 improvements)


REQUIREMENTS
============
Python 3.10+

    pip install -r requirements.txt

Packages: numpy>=1.24, torch>=2.0, matplotlib>=3.7, tqdm>=4.65
GPU (optional): CUDA-capable GPU gives ~4x speedup for DQN training.


QUICK START (FULL PIPELINE)
============================

# 1. Install dependencies
pip install -r requirements.txt

# 2. Train all RL agents
python train.py --game tictactoe --agent qlearning --episodes 100000
python train.py --game tictactoe --agent dqn --episodes 50000
python train.py --game connect4  --agent qlearning --episodes 500000 --opponent random
python train.py --game connect4  --agent dqn --episodes 50000 --cnn --curriculum \
    --curriculum-switch 25000

# 3. Run scalability benchmark
python scalability_test.py --timeout 60 --depths 1 2 3 4 5 6

# 4. Evaluate all agents and generate plots
python evaluate.py --games all --n-games 500

# 5. Run DQN ablation
python ablation.py --game connect4 --episodes 50000
python ablation.py --game tictactoe --episodes 50000

# 6. Play interactively
python demo.py --game tictactoe --agent minimax_ab --human-player 1


TRAINING
========

General syntax:
    python train.py --game GAME --agent AGENT [options]

Games:   tictactoe | connect4
Agents:  qlearning | dqn

--- TicTacToe ---

# Q-Learning (100k episodes vs DefaultOpponent)
python train.py --game tictactoe --agent qlearning --episodes 100000

# DQN — standard 1-step (30k episodes, curriculum)
python train.py --game tictactoe --agent dqn --episodes 30000 --curriculum

# DQN — N-step returns (n=3)
python train.py --game tictactoe --agent dqn --episodes 50000 --n-step 3

--- Connect4 ---

# Q-Learning (500k episodes vs random opponent — tabular is intractable on C4)
python train.py --game connect4 --agent qlearning --episodes 500000 --opponent random

# DQN with CNN + curriculum (recommended — matches report model)
python train.py --game connect4 --agent dqn --episodes 50000 --cnn \
    --cnn-filters 64 --cnn-hidden 256 --n-step 1 \
    --curriculum --curriculum-switch 25000

# DQN self-play (for comparison; expect co-adaptation failure)
python train.py --game connect4 --agent dqn --episodes 200000 --opponent selfplay

# Resume from checkpoint
python train.py --game connect4 --agent dqn --episodes 50000 --cnn --curriculum \
    --load-path models/connect4_dqn.pt

--- Training options ---

  --alpha FLOAT            Q-learning rate (default: 0.1)
  --gamma FLOAT            Discount factor (default: 0.99)
  --lr FLOAT               DQN learning rate (default: 1e-4)
  --batch-size INT         DQN batch size (default: 64)
  --n-step INT             N-step return horizon (default: 1)
  --reward-shaping         Enable potential-based reward shaping
  --cnn                    Use CNN Dueling architecture (Connect4 only)
  --cnn-filters INT        CNN filter count — layers 1/2/3 (default: 64)
  --cnn-hidden INT         CNN FC hidden units (default: 256)
  --curriculum             Phase 1 vs Random, Phase 2 vs DefaultOpponent
  --curriculum-switch INT  Episode to switch phases (default: 10000 TTT / 25000 C4)
  --opponent STR           default | random | selfplay (default: default)
  --eval-every INT         Evaluation frequency in episodes (default: 5000)
  --load-path PATH         Resume training from checkpoint file
  --seed INT               Random seed (default: 42)


EVALUATION
==========

# Evaluate all agents on both games (500 games each)
python evaluate.py --games all --n-games 500

# TicTacToe only
python evaluate.py --games tictactoe --n-games 1000

# Connect4 only (200 games — AB is slower)
python evaluate.py --games connect4 --n-games 200

# Skip RL agents (Minimax + MCTS only, no trained models needed)
python evaluate.py --games all --n-games 100 --no-rl

Output files:
  results/eval_tictactoe.json       — full metrics including Wilson 95% CIs
  results/eval_connect4.json
  plots/tictactoe_vs_default.png    — bar chart vs DefaultOpponent
  plots/connect4_vs_default.png
  plots/tictactoe_heatmap.png       — round-robin win-rate heatmap
  plots/connect4_heatmap.png

Console output sections:
  [A]  vs DefaultOpponent   — win rate + Wilson 95% CI per agent
  [B]  Round-robin          — head-to-head win rates (all pairs)
  [B2] Pairwise z-tests     — two-proportion z-test (H0: p1 == p2)
  [B3] Elo ratings          — 400-point scale, iterated to convergence
  [C]  Feature matrix       — algorithm properties comparison


ABLATION STUDY
==============

Tests five DQN variants: Full | No-Double | No-Dueling | No-PER | No-Soft-Update

# Connect4 ablation (main result — ~2 hrs on GPU)
python ablation.py --game connect4 --episodes 50000

# TicTacToe ablation
python ablation.py --game tictactoe --episodes 50000 --eval-every 5000 --eval-games 500

# Quick smoke-test (fast, not for final results)
python ablation.py --game tictactoe --episodes 5000 --eval-every 1000

Output: results/ablation_connect4.json, console summary table with z-tests vs Full.


ADDITIONAL EXPERIMENTS
======================

# N-step returns comparison (n = 1, 3, 5) on Connect4
python nstep_comparison.py

# Potential-based reward shaping comparison on Connect4
python reward_shaping_comparison.py

# Multi-seed DQN stability check (seeds 42, 123, 777)
python multi_seed_eval.py

# Curriculum vs self-play comparison on TicTacToe
python selfplay_comparison.py

# First-mover advantage — split win rates as P1 vs P2 per algorithm
python firstmover_analysis.py --games all --n-games 200
  Output: results/firstmover_{game}.json  plots/{game}_firstmover.png
  Options: --games tictactoe|connect4|all  --n-games INT  --no-rl

# Game-length distribution — how quickly each agent resolves games
python gamelength_analysis.py --games all --n-games 200
  Output: results/gamelength_{game}.json  plots/{game}_gamelength.png
  Options: --games tictactoe|connect4|all  --n-games INT  --no-rl

# MLP vs CNN DQN statistical comparison (Connect4)
# Requires models/dqn_connect4.pt (CNN) and models/dqn_connect4_mlp.pt (MLP).
# If MLP checkpoint is absent it will be trained from scratch (~8k episodes).
python mlp_vs_cnn_comparison.py --n-games 200
  Output: results/mlp_vs_cnn_connect4.json  plots/connect4_mlp_vs_cnn.png
  Options: --train-mlp  --train-both  --mlp-episodes INT  --cnn-episodes INT

# MCTS simulation-budget sweep (budgets 50–1000 vs DefaultOpponent)
python mcts_budget_sweep.py --games all --n-games 100
  Output: results/mcts_budget_{game}.json  plots/{game}_mcts_budget.png
  Options: --games tictactoe|connect4|all  --n-games INT
           --budgets 50,100,300,500,1000  (comma-separated)

All scripts save results to results/ and plots to plots/.


SCALABILITY TEST
================

# Quick run (60s per depth, depths 1–6)
python scalability_test.py --timeout 60 --depths 1 2 3 4 5 6

# Full assignment run (30-min timeout for plain Minimax at depth 7+)
python scalability_test.py --timeout 1800

Output: results/scalability_results.json
Measures node count and wall-clock time for plain Minimax and Minimax+AB
at each depth from the initial empty Connect4 board.


GUI (Interactive Application)
==============================

Launch the graphical interface:

    python gui.py

The GUI opens as a standalone application window (1080x680, centred on screen).

Layout
------
  Left sidebar   : all settings — game, agents, depth, AI delay, model path,
                   New Game / Stop buttons, scoreboard
  Centre canvas  : live game board (scales with window)
  Right panel    : move log with scrollback

Controls
--------
  TicTacToe  : click any empty cell on your turn
  Connect4   : click a column to drop your disc; a preview disc appears
               above the column as you hover so you can see where it will land
  F11        : toggle fullscreen
  Escape     : exit fullscreen

Agent options (per player)
--------------------------
  Human          — you click to play
  Minimax        — full-depth (TTT) or depth-limited (C4)
  Minimax + AB   — alpha-beta pruning + IDDFS + transposition table
  MCTS           — 1000 simulations (TTT) / 300 simulations (C4)
  Q-Learning     — loads models/qlearning_<game>.pkl if present
  DQN            — loads models/dqn_<game>.pt if present
  DefaultOpponent — rule-based (win > block > random)
  Random         — uniform random moves

Settings
--------
  Minimax Depth  : 0 = unlimited (only safe for TicTacToe); recommended 4–6 for C4
  AI Move Delay  : seconds to wait before each AI move (0 = instant, 3 = slow)
  RL Model Path  : override default model path for Q-Learning or DQN (browse button)

Scoreboard persists across games in the same session. "Reset Scores" clears it.

Note on Connect4 + MCTS: MCTS plays as Player 1 (Yellow). If the game ends
while you (Red) have only placed 2–3 pieces, the AI won by connecting 4 yellow
discs — the white dashed win line shows which 4 discs triggered the win.


DEMO (Terminal / Command-line)
==============================

# Play against Minimax+AB — TicTacToe, you are Player 1
python demo.py --game tictactoe --agent minimax_ab --human-player 1

# Play against DQN — Connect4, you are Player 2
python demo.py --game connect4 --agent dqn --human-player 2

# Watch MCTS vs DefaultOpponent (Connect4, 3 games auto-played)
python demo.py --game connect4 --agent1 mcts --agent2 default --watch --n-games 3

# Watch Minimax+AB vs MCTS (TicTacToe) with 0.5s delay between moves
python demo.py --game tictactoe --agent1 minimax_ab --agent2 mcts --watch --delay 0.5

Available agent names: minimax | minimax_ab | mcts | qlearning | dqn | default | random


TESTS
=====

python test_all.py

Runs 261 automated checks across:
  - Game mechanics: winner detection (rows/cols/diags), draw, illegal moves, gravity
  - Agent correctness: Minimax never plays into immediate loss; MM vs MM+AB agree
    on all TTT positions; MCTS never loses vs random over 1000 games
  - Statistical utilities: Wilson CI at p=0/0.5/1, z-test, Elo convergence


ALGORITHMS SUMMARY
==================

Algorithm        Game     Approach                          Inference
---------------------------------------------------------------------------
Minimax          TTT      Full-depth recursive              <1 ms
Minimax+AB       C4       IDDFS d=6, alpha-beta, TT         ~111 ms/move
MCTS/UCT         TTT/C4   UCB1, 1000/300 simulations        ~80/220 ms/move
Tabular Q-Learning TTT    Q-table, 5478 states              <1 ms
DQN (CNN)        C4       Double+Dueling+PER+CNN, 50k eps   <1 ms

DQN improvements:  Double DQN | Dueling Network | PER (SumTree) |
                   Soft Polyak update (tau=0.005) | Huber loss |
                   N-step returns | CNN backbone (Connect4)


NOTES
=====

Connect4 full-depth Minimax is physically intractable: ~4.5 trillion nodes
(Tromp 2008). IDDFS to depth=6 with alpha-beta achieves 131x speedup over
plain minimax at that depth (0.111s vs 14.5s per move from initial position).

All win-rate results include 95% Wilson score CIs (accurate near p=0/1,
unlike Wald intervals). Statistical comparisons use two-proportion z-tests.
Elo ratings are computed by iterative convergence over 100 round-robin passes.

Potential-based reward shaping (Ng et al. 1999) is implemented but produces
no significant improvement (z=-0.42, p=0.675 on Connect4) — consistent with
the theoretical guarantee that shaping cannot change the optimal policy.
