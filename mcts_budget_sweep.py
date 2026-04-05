"""
MCTS simulation-budget sweep.

Evaluates MCTSAgent at increasing simulation budgets (n_simulations) against
DefaultOpponent on both TicTacToe and Connect4, and plots win rate and mean
move-time vs budget.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from games.tictactoe import TicTacToe
from games.connect4 import Connect4
from agents.mcts import MCTSAgent
from agents.default_opponent import DefaultOpponent
from utils.evaluation import _wilson_ci

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ---------------------------------------------------------------------------
# Timed evaluation
# ---------------------------------------------------------------------------

def evaluate_mcts_budget(game_factory, budget: int, n_games: int) -> dict:
    """
    Play n_games of MCTS (at `budget` simulations) vs DefaultOpponent.
    Tracks win rate and mean move time for MCTS.
    """
    agent    = MCTSAgent(n_simulations=budget)
    opponent = DefaultOpponent()

    if n_games % 2 != 0:
        n_games += 1

    wins   = 0
    draws  = 0
    losses = 0
    move_times = []

    for i in range(n_games):
        game = game_factory()
        game.reset()
        agent_player = 1 if i % 2 == 0 else 2
        opp_player   = 3 - agent_player
        agents_map   = {agent_player: agent, opp_player: opponent}

        while not game.done:
            p = game.current_player
            if p == agent_player:
                t0 = time.perf_counter()
                action = agent.select_action(game, p)
                move_times.append(time.perf_counter() - t0)
            else:
                action = opponent.select_action(game, p)
            game.make_move(action)

        w = game.winner
        if w == agent_player:
            wins += 1
        elif w == opp_player:
            losses += 1
        else:
            draws += 1

    wr   = wins / n_games
    ci   = _wilson_ci(wins, n_games)
    mt   = float(np.mean(move_times)) if move_times else 0.0
    mt_std = float(np.std(move_times)) if move_times else 0.0

    return {
        "budget":       budget,
        "n_games":      n_games,
        "wins":         wins,
        "draws":        draws,
        "losses":       losses,
        "win_rate":     wr,
        "win_ci95":     ci,
        "mean_move_s":  mt,
        "std_move_s":   mt_std,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_sweep(results: list, game_title: str, save_path: str):
    if not HAS_MPL:
        return

    budgets = [r["budget"]      for r in results]
    wr      = [r["win_rate"]    for r in results]
    ci_lo   = [max(0.0, r["win_rate"] - r["win_ci95"][0]) for r in results]
    ci_hi   = [max(0.0, r["win_ci95"][1] - r["win_rate"]) for r in results]
    mt      = [r["mean_move_s"] * 1000 for r in results]   # → ms

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    # --- Win rate vs budget ---
    ax1.errorbar(budgets, wr, yerr=[ci_lo, ci_hi],
                 marker="o", color="#2980b9", linewidth=1.8,
                 capsize=5, markersize=6, label="Win rate")
    ax1.set_xscale("log")
    ax1.set_xlabel("Simulation budget (log scale)")
    ax1.set_ylabel("Win Rate vs DefaultOpponent")
    ax1.set_ylim(0, 1.05)
    ax1.set_title(f"{game_title}: MCTS Win Rate vs Budget\n(95% Wilson CIs)")
    ax1.xaxis.grid(True, alpha=0.2, which="both")
    ax1.yaxis.grid(True, alpha=0.3)
    ax1.set_xticks(budgets)
    ax1.set_xticklabels([str(b) for b in budgets], rotation=30, fontsize=8)

    for x_, y_ in zip(budgets, wr):
        ax1.annotate(f"{y_*100:.0f}%",
                     xy=(x_, y_), xytext=(0, 8),
                     textcoords="offset points",
                     ha="center", fontsize=7.5)

    # --- Move time vs budget ---
    ax2.plot(budgets, mt, marker="s", color="#e67e22",
             linewidth=1.8, markersize=6)
    ax2.set_xscale("log")
    ax2.set_xlabel("Simulation budget (log scale)")
    ax2.set_ylabel("Mean move time (ms)")
    ax2.set_title(f"{game_title}: MCTS Move Time vs Budget\n(linear compute cost expected)")
    ax2.xaxis.grid(True, alpha=0.2, which="both")
    ax2.yaxis.grid(True, alpha=0.3)
    ax2.set_xticks(budgets)
    ax2.set_xticklabels([str(b) for b in budgets], rotation=30, fontsize=8)

    for x_, y_ in zip(budgets, mt):
        ax2.annotate(f"{y_:.1f}ms",
                     xy=(x_, y_), xytext=(0, 8),
                     textcoords="offset points",
                     ha="center", fontsize=7.5)

    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def _print_results(results: list, game_title: str):
    print(f"\n{'='*68}")
    print(f"  {game_title} — MCTS Budget Sweep (vs DefaultOpponent)")
    print(f"{'='*68}")
    hdr = f"{'Budget':>8} {'Win%':>7} {'Draw%':>7} {'Loss%':>7}  {'CI95 lo':>8}  {'CI95 hi':>8}  {'ms/move':>9}"
    print(hdr)
    print("-" * 68)
    for r in results:
        lo, hi = r["win_ci95"]
        print(f"{r['budget']:>8d} "
              f"{r['win_rate']*100:>6.1f}% "
              f"{r['draws']/r['n_games']*100:>6.1f}% "
              f"{r['losses']/r['n_games']*100:>6.1f}%  "
              f"{lo*100:>7.1f}%   {hi*100:>7.1f}%  "
              f"{r['mean_move_s']*1000:>8.1f}ms")


# ---------------------------------------------------------------------------
# Per-game runner
# ---------------------------------------------------------------------------

def run_game(game_name: str, budgets: list, n_games: int):
    is_ttt       = (game_name == "tictactoe")
    game_factory = TicTacToe if is_ttt else Connect4
    game_title   = "TicTacToe" if is_ttt else "Connect4"

    print(f"\n  Running MCTS budget sweep: {game_title}, "
          f"budgets={budgets}, {n_games} games each…")

    results = []
    for b in budgets:
        print(f"    budget={b}…", end=" ", flush=True)
        r = evaluate_mcts_budget(game_factory, b, n_games)
        results.append(r)
        print(f"win={r['win_rate']*100:.1f}%  "
              f"{r['mean_move_s']*1000:.1f}ms/move")

    _print_results(results, game_title)

    os.makedirs("results", exist_ok=True)
    os.makedirs("plots",   exist_ok=True)

    out_path = f"results/mcts_budget_{game_name}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved: {out_path}")

    _plot_sweep(results, game_title, f"plots/{game_name}_mcts_budget.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="MCTS simulation-budget sweep for TicTacToe and Connect4")
    parser.add_argument("--games",   default="all",
                        choices=["all", "tictactoe", "connect4"])
    parser.add_argument("--n-games", type=int, default=100,
                        help="Games per budget point (even number)")
    parser.add_argument("--budgets", default="50,100,300,500,1000",
                        help="Comma-separated simulation budgets")
    args = parser.parse_args()

    budgets = [int(b.strip()) for b in args.budgets.split(",")]

    games = (["tictactoe", "connect4"] if args.games == "all"
             else [args.games])

    for g in games:
        run_game(g, budgets, args.n_games)


if __name__ == "__main__":
    main()
