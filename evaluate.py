"""
Master evaluation script: compare all algorithms and generate plots.

Runs comprehensive head-to-head comparisons for both games and saves:
  - results/eval_tictactoe.json
  - results/eval_connect4.json
  - plots/  (multiple .png files)

Usage:
    # Evaluate all algorithms on both games (requires trained RL models)
    python evaluate.py --games all --n-games 500

    # TicTacToe only
    python evaluate.py --games tictactoe --n-games 1000

    # Connect4 only (slower)
    python evaluate.py --games connect4 --n-games 200

    # Quick smoke-test (no RL models needed, minimax + default opponent only)
    python evaluate.py --games all --n-games 100 --no-rl
"""
import argparse
import json
import os
import sys
import warnings
from typing import Dict, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from games.tictactoe import TicTacToe
from games.connect4 import Connect4
from agents.minimax import MinimaxAgent
from agents.mcts import MCTSAgent
from agents.qlearning import QLearningAgent
from agents.dqn import DQNAgent
from agents.default_opponent import DefaultOpponent, RandomAgent
from utils.evaluation import evaluate_agents, round_robin, compute_elo, _two_proportion_z_test

# Try to import matplotlib; gracefully degrade if not installed
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    warnings.warn("matplotlib not found — plots will be skipped.")


# ------------------------------------------------------------------
# Plot helpers
# ------------------------------------------------------------------

def _bar_chart(
    labels: list,
    win_rates: list,
    draw_rates: list,
    loss_rates: list,
    title: str,
    save_path: str,
) -> None:
    if not HAS_MATPLOTLIB:
        return

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.5), 5))
    ax.bar(x - width, win_rates, width, label="Win", color="#2ecc71")
    ax.bar(x, draw_rates, width, label="Draw", color="#f39c12")
    ax.bar(x + width, loss_rates, width, label="Loss", color="#e74c3c")

    ax.set_ylabel("Rate")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.yaxis.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot: {save_path}")


def _heatmap(
    names: list,
    matrix: np.ndarray,
    title: str,
    save_path: str,
    fmt: str = ".2f",
) -> None:
    """Win-rate heat-map for round-robin results."""
    if not HAS_MATPLOTLIB:
        return

    fig, ax = plt.subplots(figsize=(len(names) + 1, len(names) + 1))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="RdYlGn")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Opponent")
    ax.set_ylabel("Agent")
    ax.set_title(title)

    for i in range(len(names)):
        for j in range(len(names)):
            val = matrix[i, j]
            text_color = "white" if val < 0.3 or val > 0.7 else "black"
            ax.text(j, i, f"{val:{fmt}}", ha="center", va="center",
                    fontsize=9, color=text_color)

    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot: {save_path}")


def _training_curves(
    histories: Dict[str, dict],
    title: str,
    save_path: str,
) -> None:
    """Plot win-rate training curves for multiple agents."""
    if not HAS_MATPLOTLIB:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"]

    for i, (name, hist) in enumerate(histories.items()):
        if not hist.get("checkpoints"):
            continue
        c = colors[i % len(colors)]
        eps = hist["checkpoints"]
        ax.plot(eps, hist["win_rates"], label=f"{name} win", color=c, linewidth=2)
        ax.plot(eps, hist["draw_rates"], label=f"{name} draw", color=c,
                linewidth=1, linestyle="--", alpha=0.6)

    ax.set_xlabel("Training Episodes")
    ax.set_ylabel("Rate")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.yaxis.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved plot: {save_path}")


# ------------------------------------------------------------------
# Agent builder
# ------------------------------------------------------------------

def build_agents(
    game_name: str,
    load_rl: bool = True,
    include_slow_minimax: bool = False,
) -> Dict[str, object]:
    """
    Instantiate all agents for a given game.
    RL agents are loaded from disk if load_rl=True and models exist.

    Args:
        include_slow_minimax: When True, also include plain Minimax (no
            alpha-beta) for Connect4.  This is VERY slow (~8s/game at
            depth 6) and should only be used for explicit ablation studies.
            Default False keeps the standard evaluation fast.
    """
    agents = {}

    if game_name == "tictactoe":
        # Minimax agents (TicTacToe: full depth is feasible)
        agents["Minimax"] = MinimaxAgent(use_alpha_beta=False, max_depth=None)
        agents["Minimax+AB"] = MinimaxAgent(use_alpha_beta=True, max_depth=None)
        # MCTS: 1000 simulations gives strong play on the small TTT tree
        agents["MCTS(1000)"] = MCTSAgent(n_simulations=1000)

        if load_rl:
            # Q-learning
            ql = QLearningAgent(n_actions=TicTacToe.N_ACTIONS)
            path = "models/qlearning_tictactoe.pkl"
            if os.path.exists(path):
                ql.load(path)
                ql.epsilon = 0.0    # greedy evaluation
                agents["Q-learning"] = ql
            else:
                print(f"  [WARN] {path} not found — skipping Q-learning")

            # DQN
            dqn = DQNAgent(
                state_size=TicTacToe.STATE_SIZE,
                action_size=TicTacToe.N_ACTIONS,
                hidden_sizes=(128, 64),
            )
            path = "models/dqn_tictactoe.pt"
            if os.path.exists(path):
                dqn.load(path)
                dqn.epsilon = 0.0
                agents["DQN"] = dqn
            else:
                print(f"  [WARN] {path} not found — skipping DQN")

    else:  # connect4
        # Plain Minimax at depth 6 is extremely slow without pruning (~8s/game).
        # It is omitted by default; use --full-minimax to include it as an ablation.
        if include_slow_minimax:
            agents["Minimax(d=6)"] = MinimaxAgent(use_alpha_beta=False, max_depth=6,
                                                  use_transposition_table=True)
        agents["Minimax+AB(d=6)"] = MinimaxAgent(use_alpha_beta=True, max_depth=6,
                                                 use_transposition_table=True)
        # MCTS: 300 simulations balances play quality vs evaluation speed for C4
        agents["MCTS(300)"] = MCTSAgent(n_simulations=300)

        if load_rl:
            ql = QLearningAgent(n_actions=Connect4.N_ACTIONS)
            path = "models/qlearning_connect4.pkl"
            if os.path.exists(path):
                ql.load(path)
                ql.epsilon = 0.0
                agents["Q-learning"] = ql
            else:
                print(f"  [WARN] {path} not found — skipping Q-learning")

            path = "models/dqn_connect4.pt"
            if os.path.exists(path):
                import torch as _torch
                _ckpt = _torch.load(path, map_location="cpu", weights_only=False)
                _use_cnn    = _ckpt.get("use_cnn", False)
                _board_shape = _ckpt.get("board_shape", None)
                _cnn_filters = _ckpt.get("cnn_filters", 64)
                _cnn_hidden  = _ckpt.get("cnn_hidden", 256)
                dqn = DQNAgent(
                    state_size=Connect4.STATE_SIZE,
                    action_size=Connect4.N_ACTIONS,
                    hidden_sizes=(256, 256),
                    use_cnn=_use_cnn,
                    board_shape=_board_shape,
                    cnn_filters=_cnn_filters,
                    cnn_hidden=_cnn_hidden,
                )
                dqn.load(path)
                dqn.epsilon = 0.0
                label = "DQN(CNN)" if _use_cnn else "DQN"
                agents[label] = dqn
            else:
                print(f"  [WARN] {path} not found — skipping DQN")

    return agents


# ------------------------------------------------------------------
# Algorithm feature comparison (ablation summary table)
# ------------------------------------------------------------------

def _print_feature_table(agents: Dict[str, object]) -> None:
    """
    Print a feature-comparison table for RL agents.

    Shows which algorithmic improvements each RL agent uses, providing
    a compact ablation summary without requiring separate retraining runs.
    """
    from agents.dqn import DQNAgent
    from agents.qlearning import QLearningAgent

    rl_agents = {n: a for n, a in agents.items()
                 if isinstance(a, (DQNAgent, QLearningAgent))}
    if not rl_agents:
        return

    features = ["Double DQN", "Dueling", "PER", "Soft-tau update",
                "Huber loss", "N-step TD", "CNN backbone"]
    col_w = max(len(n) for n in rl_agents) + 2

    print("\n  [C] Algorithm feature matrix (RL agents)")
    header = f"  {'Feature':<22}" + "".join(f"{n:>{col_w}}" for n in rl_agents)
    print(header)
    print("  " + "-" * (22 + col_w * len(rl_agents)))

    def _has(agent, feat: str) -> str:
        if isinstance(agent, QLearningAgent):
            return " -- "   # tabular: none of the DQN features apply
        d = agent  # DQNAgent
        checks = {
            "Double DQN":       d.use_double_dqn,
            "Dueling":          d.use_dueling or d.use_cnn,
            "PER":              d.use_per,
            "Soft-tau update":  d.tau > 0.0,
            "Huber loss":       True,   # always used in this implementation
            "N-step TD":        True,   # implemented; n=1 = standard DQN, n>1 = multi-step
            "CNN backbone":     d.use_cnn,
        }
        if feat == "N-step TD":
            return f"n={d.n_step} " if checks.get(feat, False) else " N  "
        return " Y  " if checks.get(feat, False) else " N  "

    for feat in features:
        row = f"  {feat:<22}" + "".join(f"{_has(a, feat):>{col_w}}" for a in rl_agents.values())
        print(row)


# ------------------------------------------------------------------
# Per-game evaluation
# ------------------------------------------------------------------

def evaluate_game(
    game_name: str,
    n_games: int,
    rr_games: Optional[int] = None,
    load_rl: bool = True,
    verbose: bool = False,
    include_slow_minimax: bool = False,
) -> Dict:
    """
    Args:
        n_games:  Games per matchup when playing vs DefaultOpponent.
        rr_games: Games per pair in round-robin (default: min(n_games, 100)).
                  Capped lower because full-depth Minimax-vs-Minimax is slow.
    """
    if rr_games is None:
        rr_games = min(n_games, 100)

    GameClass = TicTacToe if game_name == "tictactoe" else Connect4
    default_opp = DefaultOpponent()

    agents = build_agents(game_name, load_rl=load_rl,
                          include_slow_minimax=include_slow_minimax)
    if not agents:
        print(f"  No agents available for {game_name}.")
        return {}

    print(f"\n  Agents: {list(agents.keys())}")
    all_results = {}

    # ---- 1. Each agent vs DefaultOpponent ----------------------------
    print(f"\n  [A] vs DefaultOpponent ({n_games} games each)")
    vs_default = {}
    for name, agent in agents.items():
        print(f"    {name}...", end=" ", flush=True)
        stats = evaluate_agents(
            game_factory=GameClass,
            agent1=agent,
            agent2=default_opp,
            n_games=n_games,
            agent1_name=name,
            agent2_name="DefaultOpponent",
        )
        vs_default[name] = stats
        w_lo, w_hi = stats["agent1_win_ci95"]
        d_lo, d_hi = stats["draw_ci95"]
        l_lo, l_hi = stats["agent2_win_ci95"]
        print(
            f"W={stats['agent1_win_rate']:.3f} [{w_lo:.3f},{w_hi:.3f}]  "
            f"D={stats['draw_rate']:.3f} [{d_lo:.3f},{d_hi:.3f}]  "
            f"L={stats['agent2_win_rate']:.3f} [{l_lo:.3f},{l_hi:.3f}]  "
            f"(95% CI, n={n_games})"
        )
    all_results["vs_default"] = vs_default

    # ---- 2. Round-robin tournament -----------------------------------
    print(f"\n  [B] Round-robin tournament ({rr_games} games per pair)")
    rr_results = round_robin(
        game_factory=GameClass,
        agents=agents,
        n_games=rr_games,
        verbose=True,
    )

    # Print pairwise z-test significance for each matchup
    print(f"\n  [B2] Pairwise win-rate significance (two-proportion z-test)")
    for (n1, n2), stats in rr_results.items():
        z = stats.get("win_rate_z", 0.0)
        p = stats.get("win_rate_p", 1.0)
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        print(
            f"    {n1:20s} vs {n2:20s}  "
            f"W={stats['agent1_win_rate']:.3f} vs {stats['agent2_win_rate']:.3f}  "
            f"z={z:+.2f}  p={p:.4f}  {sig}"
        )

    # ---- Elo ratings from round-robin --------------------------------
    elo_ratings = compute_elo(rr_results)
    print(f"\n  [B3] Elo ratings (K=32, initial=1500, {rr_games} games/pair)")
    for rank, (name, elo) in enumerate(elo_ratings.items(), 1):
        print(f"    #{rank:2d}  {name:<25s}  Elo={elo:.1f}")
    elo_vals = list(elo_ratings.values())
    elo_spread = max(elo_vals) - min(elo_vals) if elo_vals else 0
    if elo_spread < 100:
        print(
            f"\n  [Note] Elo ratings are tightly clustered (spread={elo_spread:.0f} pts).\n"
            f"         This is expected for near-draw games (e.g. TicTacToe with optimal play):\n"
            f"         Minimax forces draws against all opponents, leaving little signal\n"
            f"         for Elo to differentiate. Connect4 Elo shows clearer separation."
        )
    all_results["elo_ratings"] = elo_ratings

    # Convert to serialisable format
    all_results["round_robin"] = {
        f"{k[0]} vs {k[1]}": v for k, v in rr_results.items()
    }

    # ---- 3. Build win-rate matrix for heatmap -------------------------
    agent_names = list(agents.keys())
    n = len(agent_names)
    matrix = np.full((n, n), 0.5)   # diagonal = 0.5 (self-play placeholder)

    for (n1, n2), stats in rr_results.items():
        i = agent_names.index(n1)
        j = agent_names.index(n2)
        matrix[i, j] = stats["agent1_win_rate"]
        matrix[j, i] = stats["agent2_win_rate"]

    all_results["win_rate_matrix"] = {
        "names": agent_names,
        "matrix": matrix.tolist(),
    }

    # ---- 4. Q-learning scalability note (printed when applicable) ----
    for name, agent in agents.items():
        if hasattr(agent, "state_space_coverage") and "Q-learning" in name:
            print(f"\n  [Note] {name} state-space coverage:")
            print(f"    {agent.state_space_coverage()}")
            print(
                "    Tabular Q-learning cannot converge on Connect4 (~4.5T states).\n"
                "    Zero or near-zero win rate is expected behaviour.\n"
                "    See agents/qlearning.py docstring for analysis."
            )

    # ---- 5. Algorithm feature comparison table (RL agents) -----------
    _print_feature_table(agents)

    # ---- Plots -------------------------------------------------------
    os.makedirs("plots", exist_ok=True)
    game_title = game_name.replace("tictactoe", "TicTacToe").replace("connect4", "Connect4")

    # Bar chart: vs DefaultOpponent
    labels = list(vs_default.keys())
    wins  = [vs_default[n]["agent1_win_rate"] for n in labels]
    draws = [vs_default[n]["draw_rate"] for n in labels]
    losses = [vs_default[n]["agent2_win_rate"] for n in labels]
    _bar_chart(
        labels, wins, draws, losses,
        title=f"{game_title}: All Agents vs Default Opponent",
        save_path=f"plots/{game_name}_vs_default.png",
    )

    # Heatmap: round-robin
    _heatmap(
        agent_names, matrix,
        title=f"{game_title}: Round-Robin Win-Rate Heatmap",
        save_path=f"plots/{game_name}_heatmap.png",
    )

    return all_results


# ------------------------------------------------------------------
# Training curve plots (loaded from saved history JSON files)
# ------------------------------------------------------------------

def plot_training_curves(game_name: str) -> None:
    """Load saved training histories and generate training curve plots."""
    histories = {}
    for agent_type in ["qlearning", "dqn"]:
        path = f"results/{agent_type}_{game_name}_history.json"
        if os.path.exists(path):
            with open(path) as f:
                histories[agent_type.upper()] = json.load(f)

    if histories:
        game_title = game_name.replace("tictactoe", "TicTacToe").replace("connect4", "Connect4")
        _training_curves(
            histories,
            title=f"{game_title}: RL Training Curves (vs DefaultOpponent)",
            save_path=f"plots/{game_name}_training_curves.png",
        )


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Evaluate all agents and generate report plots")
    p.add_argument(
        "--games",
        choices=["tictactoe", "connect4", "all"],
        default="all",
    )
    p.add_argument("--n-games", type=int, default=500, help="Games per matchup (vs DefaultOpponent).")
    p.add_argument("--rr-games", type=int, default=100,
                   help="Games per pair in round-robin (default 100; full Minimax is slow).")
    p.add_argument(
        "--no-rl",
        action="store_true",
        help="Skip RL agents (useful if models have not been trained yet).",
    )
    p.add_argument(
        "--full-minimax",
        action="store_true",
        help=(
            "Include plain Minimax (no alpha-beta) in Connect4 evaluation. "
            "WARNING: depth-6 plain Minimax is extremely slow (~8s/game). "
            "Use only for ablation studies; omit from standard evaluations."
        ),
    )
    p.add_argument("--verbose", action="store_true", help="Print board during play.")
    args = p.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    games = ["tictactoe", "connect4"] if args.games == "all" else [args.games]

    for game_name in games:
        print(f"\n{'='*60}")
        print(f"  Evaluating {game_name.upper()}  ({args.n_games} games/matchup)")
        print("=" * 60)

        results = evaluate_game(
            game_name=game_name,
            n_games=args.n_games,
            rr_games=args.rr_games,
            load_rl=not args.no_rl,
            verbose=args.verbose,
            include_slow_minimax=args.full_minimax,
        )

        # Save raw results
        out_path = f"results/eval_{game_name}.json"
        # Remove non-serializable numpy arrays before saving
        results_serializable = json.loads(
            json.dumps(results, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        )
        with open(out_path, "w") as f:
            json.dump(results_serializable, f, indent=2)
        print(f"\n  Results saved to {out_path}")

        # Training curves
        if not args.no_rl:
            plot_training_curves(game_name)

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
