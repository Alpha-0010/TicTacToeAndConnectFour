REQUIREMENTS
============
Python 3.10+

    pip install -r requirements.txt

Packages: numpy>=1.24, torch>=2.0, matplotlib>=3.7, tqdm>=4.65
GPU (optional): CUDA-capable GPU for DQN training.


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

Launch the graphical interface: python gui.py

DEMO (Terminal)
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
