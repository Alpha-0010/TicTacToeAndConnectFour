"""
Game-length distribution analysis.

For each agent, collects the number of moves per game (against DefaultOpponent)
and plots box-plots + histograms showing how quickly/slowly each algorithm ends
games.  Short games suggest decisive play; long games indicate a defensive or
draw-prone style.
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
from agents.default_opponent import DefaultOpponent
from utils.evaluation import evaluate_agents

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ---------------------------------------------------------------------------
# Stats helper
# ---------------------------------------------------------------------------

def _length_stats(lengths: list) -> dict:
    a = np.array(lengths, dtype=float)
    return {
        "mean":   float(np.mean(a)),
        "median": float(np.median(a)),
        "std":    float(np.std(a)),
        "min":    int(np.min(a)),
        "max":    int(np.max(a)),
        "p25":    float(np.percentile(a, 25)),
        "p75":    float(np.percentile(a, 75)),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_gamelength(all_data: list, game_title: str, save_path: str,
                     max_moves: int):
    """
    Two-panel figure:
      Left  — box plot of game lengths per agent
      Right — overlaid histograms (normalised to density)
    """
    if not HAS_MPL:
        return

    names   = [d["agent"] for d in all_data]
    lengths = [d["lengths"] for d in all_data]
    n       = len(names)

    colors = plt.cm.tab10(np.linspace(0, 0.9, n))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(10, n * 1.5 + 4), 5))

    # --- Box plot ---
    bp = ax1.boxplot(lengths, patch_artist=True, notch=False,
                     medianprops=dict(color="black", linewidth=1.5))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax1.set_xticks(range(1, n + 1))
    ax1.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("Moves per game")
    ax1.set_title(f"{game_title}: Game-length Box Plot")
    ax1.yaxis.grid(True, alpha=0.3)

    # Annotate median
    for i, d in enumerate(all_data):
        ax1.text(i + 1, d["stats"]["median"] + 0.3,
                 f"{d['stats']['median']:.0f}",
                 ha="center", va="bottom", fontsize=7.5, color="#333333")

    # --- Histogram ---
    bins = range(1, max_moves + 2)
    for col, d in zip(colors, all_data):
        ax2.hist(d["lengths"], bins=bins, density=True,
                 alpha=0.45, color=col, label=d["agent"])
    ax2.set_xlabel("Moves per game")
    ax2.set_ylabel("Density")
    ax2.set_title(f"{game_title}: Game-length Distribution")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.xaxis.grid(False)
    ax2.yaxis.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def _print_results(all_data: list, game_title: str):
    print(f"\n{'='*72}")
    print(f"  {game_title} — Game-length Analysis (vs DefaultOpponent)")
    print(f"{'='*72}")
    hdr = f"{'Agent':<18} {'Mean':>6} {'Med':>5} {'Std':>6} {'Min':>4} {'Max':>4} {'IQR':>7}"
    print(hdr)
    print("-" * 72)
    for d in all_data:
        s = d["stats"]
        iqr = s["p75"] - s["p25"]
        print(f"{d['agent']:<18} "
              f"{s['mean']:>6.1f} "
              f"{s['median']:>5.0f} "
              f"{s['std']:>6.2f} "
              f"{s['min']:>4d} "
              f"{s['max']:>4d} "
              f"{iqr:>7.1f}")


# ---------------------------------------------------------------------------
# Per-game runner
# ---------------------------------------------------------------------------

def run_game(game_name: str, n_games: int, no_rl: bool):
    is_ttt       = (game_name == "tictactoe")
    game_factory = TicTacToe if is_ttt else Connect4
    game_title   = "TicTacToe" if is_ttt else "Connect4"
    opponent     = DefaultOpponent()
    max_moves    = 9 if is_ttt else 42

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
                agents["Q-Learning"] = ql
            else:
                print(f"  [warn] Q-table not found at {ql_path} — skipping")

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
            print(f"  [warn] DQN model not found at {dqn_path} — skipping")

    print(f"\n  Running game-length analysis: {game_title}, {n_games} games per agent...")
    all_data = []
    for name, agent in agents.items():
        print(f"    {name}...", end=" ", flush=True)
        result = evaluate_agents(game_factory, agent, opponent,
                                 n_games=n_games,
                                 agent1_name=name,
                                 agent2_name="DefaultOpponent")
        lengths = result["game_lengths"]
        stats   = _length_stats(lengths)
        all_data.append({"agent": name, "lengths": lengths, "stats": stats})
        print(f"mean={stats['mean']:.1f}  med={stats['median']:.0f}  "
              f"std={stats['std']:.2f}  [{stats['min']}-{stats['max']}]")

    _print_results(all_data, game_title)

    os.makedirs("results", exist_ok=True)
    os.makedirs("plots",   exist_ok=True)

    # Serialise
    out_path = f"results/gamelength_{game_name}.json"
    with open(out_path, "w") as f:
        json.dump([{"agent": d["agent"], "stats": d["stats"],
                    "lengths": d["lengths"]} for d in all_data],
                  f, indent=2)
    print(f"\n  Results saved: {out_path}")

    _plot_gamelength(all_data, game_title,
                     f"plots/{game_name}_gamelength.png",
                     max_moves=max_moves)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Game-length distribution analysis for TicTacToe and Connect4")
    parser.add_argument("--games",   default="all",
                        choices=["all", "tictactoe", "connect4"])
    parser.add_argument("--n-games", type=int, default=200,
                        help="Games per agent vs DefaultOpponent")
    parser.add_argument("--no-rl",   action="store_true",
                        help="Skip RL agents (no trained models needed)")
    args = parser.parse_args()

    games = (["tictactoe", "connect4"] if args.games == "all"
             else [args.games])

    for g in games:
        run_game(g, args.n_games, args.no_rl)


if __name__ == "__main__":
    main()
