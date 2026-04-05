"""
First-mover advantage analysis.

Splits evaluation results by whether each agent played as Player 1 (moves first)
or Player 2 (moves second) and reports win rates for each role separately.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from games.tictactoe import TicTacToe
from games.connect4 import Connect4
from agents.minimax import MinimaxAgent
from agents.mcts import MCTSAgent
from agents.qlearning import QLearningAgent
from agents.dqn import DQNAgent
from agents.default_opponent import DefaultOpponent, RandomAgent
from utils.evaluation import _wilson_ci, _two_proportion_z_test

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ---------------------------------------------------------------------------
# Core evaluation — tracks P1 and P2 roles separately
# ---------------------------------------------------------------------------

def evaluate_firstmover(game_factory, agent, opponent, n_games: int, agent_name: str):
    """
    Play n_games alternating roles.  Returns win rates split by role.

    agent plays as Player 1 in even-indexed games, Player 2 in odd-indexed games.
    n_games is rounded up to nearest even number so roles are balanced.
    """
    if n_games % 2 != 0:
        n_games += 1

    p1_wins = p1_losses = p1_draws = 0   # games where agent was P1
    p2_wins = p2_losses = p2_draws = 0   # games where agent was P2
    half = n_games // 2

    for i in range(n_games):
        game = game_factory()
        game.reset()
        agent_is_p1 = (i % 2 == 0)
        agent_player = 1 if agent_is_p1 else 2
        opp_player   = 3 - agent_player
        agents_map   = {agent_player: agent, opp_player: opponent}

        while not game.done:
            p = game.current_player
            action = agents_map[p].select_action(game, p)
            game.make_move(action)

        w = game.winner
        agent_won = (w == agent_player)
        opp_won   = (w == opp_player)
        drew      = (w == 0 or w is None)

        if agent_is_p1:
            if agent_won: p1_wins += 1
            elif opp_won: p1_losses += 1
            else:         p1_draws  += 1
        else:
            if agent_won: p2_wins += 1
            elif opp_won: p2_losses += 1
            else:         p2_draws  += 1

    p1_wr  = p1_wins  / half
    p2_wr  = p2_wins  / half
    p1_ci  = _wilson_ci(p1_wins, half)
    p2_ci  = _wilson_ci(p2_wins, half)
    z, p   = _two_proportion_z_test(p1_wins, half, p2_wins, half)

    return {
        "agent":        agent_name,
        "n_as_p1":      half,
        "n_as_p2":      half,
        "p1_wins":      p1_wins,
        "p1_draws":     p1_draws,
        "p1_losses":    p1_losses,
        "p2_wins":      p2_wins,
        "p2_draws":     p2_draws,
        "p2_losses":    p2_losses,
        "p1_win_rate":  p1_wr,
        "p2_win_rate":  p2_wr,
        "p1_win_ci95":  p1_ci,
        "p2_win_ci95":  p2_ci,
        "advantage_pp": round((p1_wr - p2_wr) * 100, 2),  # positive = P1 advantage
        "z_stat":       round(z, 3),
        "p_value":      round(p, 4),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_firstmover(results: list, game_title: str, save_path: str):
    if not HAS_MPL:
        return

    names   = [r["agent"] for r in results]
    p1_wr   = [r["p1_win_rate"] for r in results]
    p2_wr   = [r["p2_win_rate"] for r in results]
    p1_lo   = [max(0.0, r["p1_win_rate"] - r["p1_win_ci95"][0]) for r in results]
    p1_hi   = [max(0.0, r["p1_win_ci95"][1] - r["p1_win_rate"]) for r in results]
    p2_lo   = [max(0.0, r["p2_win_rate"] - r["p2_win_ci95"][0]) for r in results]
    p2_hi   = [max(0.0, r["p2_win_ci95"][1] - r["p2_win_rate"]) for r in results]

    x     = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.8), 5))

    bars1 = ax.bar(x - width / 2, p1_wr, width,
                   label="As Player 1 (moves first)",
                   color="#3498db", alpha=0.85)
    bars2 = ax.bar(x + width / 2, p2_wr, width,
                   label="As Player 2 (moves second)",
                   color="#e74c3c", alpha=0.85)

    ax.errorbar(x - width / 2, p1_wr,
                yerr=[p1_lo, p1_hi], fmt="none",
                color="black", capsize=4, linewidth=1.2)
    ax.errorbar(x + width / 2, p2_wr,
                yerr=[p2_lo, p2_hi], fmt="none",
                color="black", capsize=4, linewidth=1.2)

    # Annotate advantage in pp above each pair
    for i, r in enumerate(results):
        adv = r["advantage_pp"]
        sig = ""
        if r["p_value"] < 0.001: sig = "***"
        elif r["p_value"] < 0.01: sig = "**"
        elif r["p_value"] < 0.05: sig = "*"
        label = f"{adv:+.1f}pp{sig}"
        ymax  = max(r["p1_win_rate"], r["p2_win_rate"]) + 0.06
        ax.text(i, ymax, label, ha="center", va="bottom",
                fontsize=8, color="#2c3e50")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Win Rate vs DefaultOpponent")
    ax.set_ylim(0, 1.15)
    ax.set_title(
        f"{game_title}: First-mover Advantage\n"
        f"Win rate as P1 vs P2 (95% Wilson CIs). "
        f"Annotation = P1 − P2 advantage in pp (* p<0.05, ** p<0.01, *** p<0.001)"
    )
    ax.legend(loc="upper right", fontsize=9)
    ax.yaxis.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def _print_results(results: list, game_title: str):
    print(f"\n{'='*65}")
    print(f"  {game_title} — First-mover Advantage Analysis")
    print(f"{'='*65}")
    hdr = f"{'Agent':<18} {'P1 Win%':>8} {'P2 Win%':>8} {'Adv (pp)':>10} {'z':>7} {'p':>7}"
    print(hdr)
    print("-" * 65)
    for r in results:
        sig = ""
        if r["p_value"] < 0.001: sig = "***"
        elif r["p_value"] < 0.01: sig = "**"
        elif r["p_value"] < 0.05: sig = "*"
        print(f"{r['agent']:<18} "
              f"{r['p1_win_rate']*100:>7.1f}% "
              f"{r['p2_win_rate']*100:>7.1f}% "
              f"{r['advantage_pp']:>+9.1f}  "
              f"{r['z_stat']:>6.2f} "
              f"{r['p_value']:>6.4f}{sig}")


# ---------------------------------------------------------------------------
# Per-game runner
# ---------------------------------------------------------------------------

def run_game(game_name: str, n_games: int, no_rl: bool):
    is_ttt = (game_name == "tictactoe")
    game_factory = TicTacToe if is_ttt else Connect4
    game_title   = "TicTacToe" if is_ttt else "Connect4"
    opponent     = DefaultOpponent()

    # Build agents
    agents = {}

    if is_ttt:
        agents["Minimax"]    = MinimaxAgent(use_alpha_beta=False, max_depth=None)
        agents["Minimax+AB"] = MinimaxAgent(use_alpha_beta=True,  max_depth=None)
        agents["MCTS"]       = MCTSAgent(n_simulations=1000)
    else:
        agents["Minimax+AB"] = MinimaxAgent(use_alpha_beta=True, max_depth=6)
        agents["MCTS"]       = MCTSAgent(n_simulations=300)

    if not no_rl:
        if is_ttt:
            ql = QLearningAgent(n_actions=9, epsilon=0.0)
            ql_path = "models/qlearning_tictactoe.pkl"
            if os.path.exists(ql_path):
                ql.load(ql_path)
            else:
                print(f"  [warn] Q-table not found at {ql_path} — skipping Q-Learning")
                ql = None
            if ql:
                agents["Q-Learning"] = ql

        dqn_path = f"models/dqn_{game_name}.pt"
        if os.path.exists(dqn_path):
            if is_ttt:
                dqn = DQNAgent(state_size=9, action_size=9,
                               hidden_sizes=(128, 64), epsilon=0.0)
            else:
                dqn = DQNAgent(state_size=42, action_size=7,
                               hidden_sizes=(256, 256),
                               use_cnn=True, board_shape=(6, 7),
                               epsilon=0.0)
            dqn.load(dqn_path)
            dqn.epsilon = 0.0
            agents["DQN"] = dqn
        else:
            print(f"  [warn] DQN model not found at {dqn_path} — skipping DQN")

    print(f"\n  Running first-mover analysis: {game_title}, {n_games} games per agent...")
    results = []
    for name, agent in agents.items():
        print(f"    {name}...", end=" ", flush=True)
        r = evaluate_firstmover(game_factory, agent, opponent, n_games, name)
        results.append(r)
        print(f"P1={r['p1_win_rate']*100:.1f}%  P2={r['p2_win_rate']*100:.1f}%  "
              f"adv={r['advantage_pp']:+.1f}pp  p={r['p_value']:.4f}")

    _print_results(results, game_title)

    os.makedirs("results", exist_ok=True)
    os.makedirs("plots",   exist_ok=True)

    out_path = f"results/firstmover_{game_name}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved: {out_path}")

    _plot_firstmover(results, game_title,
                     f"plots/{game_name}_firstmover.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="First-mover advantage analysis for TicTacToe and Connect4")
    parser.add_argument("--games",   default="all",
                        choices=["all", "tictactoe", "connect4"])
    parser.add_argument("--n-games", type=int, default=200,
                        help="Games per agent (split evenly as P1 / P2)")
    parser.add_argument("--no-rl",   action="store_true",
                        help="Skip RL agents (no trained models needed)")
    args = parser.parse_args()

    games = (["tictactoe", "connect4"] if args.games == "all"
             else [args.games])

    for g in games:
        run_game(g, args.n_games, args.no_rl)


if __name__ == "__main__":
    main()
