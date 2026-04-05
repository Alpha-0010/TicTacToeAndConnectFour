"""
MLP vs CNN DQN statistical comparison for Connect4.

Trains (or loads) both variants, evaluates them head-to-head and against
DefaultOpponent with full Wilson CI and z-test reporting.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from games.connect4 import Connect4
from agents.dqn import DQNAgent
from agents.default_opponent import DefaultOpponent
from utils.evaluation import evaluate_agents, _wilson_ci, _two_proportion_z_test
from utils.training import train_episode_dqn

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ---------------------------------------------------------------------------
# Training helper (self-play vs DefaultOpponent)
# ---------------------------------------------------------------------------

def _train_dqn(episodes: int, use_cnn: bool, save_path: str,
               print_every: int = 500):
    """
    Train a DQN agent for Connect4 against DefaultOpponent and save the model.
    Uses the project's standard train_episode_dqn helper for correctness.
    """
    opponent = DefaultOpponent()
    label    = "CNN" if use_cnn else "MLP"

    if use_cnn:
        agent = DQNAgent(state_size=42, action_size=7,
                         hidden_sizes=(256, 256),
                         use_cnn=True, board_shape=(6, 7),
                         epsilon=1.0, epsilon_min=0.05,
                         epsilon_decay=0.9995)
    else:
        agent = DQNAgent(state_size=42, action_size=7,
                         hidden_sizes=(256, 256),
                         use_cnn=False,
                         epsilon=1.0, epsilon_min=0.05,
                         epsilon_decay=0.9995)

    game = Connect4()
    print(f"  Training {label} DQN for {episodes} episodes...")
    wins = 0
    for ep in range(1, episodes + 1):
        agent_player = 1 if ep % 2 == 1 else 2
        train_episode_dqn(agent, opponent, game,
                          agent_player=agent_player, replay_freq=4)
        # Quick win-rate tracking via a greedy evaluation game
        if ep % print_every == 0:
            old_eps = agent.epsilon
            agent.epsilon = 0.0
            eval_game = Connect4()
            eval_game.reset()
            ap = 1
            agents_map = {ap: agent, 2: opponent}
            while not eval_game.done:
                p = eval_game.current_player
                eval_game.make_move(agents_map[p].select_action(eval_game, p))
            if eval_game.winner == ap:
                wins += 1
            agent.epsilon = old_eps
            print(f"    ep {ep:>6}/{episodes}  "
                  f"recent_win_sample={wins}  eps={agent.epsilon:.3f}")
            wins = 0

    agent.save(save_path)
    print(f"  Saved: {save_path}")
    return agent


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot(mlp_vs_def: dict, cnn_vs_def: dict, head2head: dict, save_path: str):
    if not HAS_MPL:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # --- Panel 1: win rates vs DefaultOpponent ---
    ax = axes[0]
    labels   = ["MLP DQN", "CNN DQN"]
    wr       = [mlp_vs_def["agent1_win_rate"], cnn_vs_def["agent1_win_rate"]]
    ci_lo    = [max(0.0, wr[0] - mlp_vs_def["agent1_win_ci95"][0]),
                max(0.0, wr[1] - cnn_vs_def["agent1_win_ci95"][0])]
    ci_hi    = [max(0.0, mlp_vs_def["agent1_win_ci95"][1] - wr[0]),
                max(0.0, cnn_vs_def["agent1_win_ci95"][1] - wr[1])]
    colors   = ["#9b59b6", "#2ecc71"]
    x        = np.arange(2)

    bars = ax.bar(x, wr, color=colors, alpha=0.82, width=0.5)
    ax.errorbar(x, wr, yerr=[ci_lo, ci_hi],
                fmt="none", color="black", capsize=5, linewidth=1.3)

    for bar, w in zip(bars, wr):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{w*100:.1f}%", ha="center", fontsize=10)

    # z-test annotation
    z, p = _two_proportion_z_test(
        mlp_vs_def["agent1_wins"], mlp_vs_def["total_games"],
        cnn_vs_def["agent1_wins"], cnn_vs_def["total_games"])
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    ax.set_title(f"Win Rate vs DefaultOpponent\n(z={z:.2f}, p={p:.4f} {sig})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Win Rate")
    ax.yaxis.grid(True, alpha=0.3)

    # --- Panel 2: head-to-head ---
    ax2  = axes[1]
    mlp_wr = head2head["agent1_win_rate"]   # MLP as agent1
    cnn_wr = head2head["agent2_win_rate"]
    dr     = head2head["draw_rate"]

    vals   = [mlp_wr, dr, cnn_wr]
    clrs   = ["#9b59b6", "#95a5a6", "#2ecc71"]
    lbls   = ["MLP wins", "Draw", "CNN wins"]
    ax2.bar(range(3), vals, color=clrs, alpha=0.82, width=0.5)
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.01, f"{v*100:.1f}%", ha="center", fontsize=10)

    z2, p2 = _two_proportion_z_test(
        head2head["agent1_wins"], head2head["total_games"],
        head2head["agent2_wins"], head2head["total_games"])
    sig2 = "***" if p2 < 0.001 else ("**" if p2 < 0.01 else ("*" if p2 < 0.05 else "ns"))
    ax2.set_title(f"Head-to-Head: MLP vs CNN\n(z={z2:.2f}, p={p2:.4f} {sig2})")
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(lbls)
    ax2.set_ylim(0, 1.2)
    ax2.set_ylabel("Rate")
    ax2.yaxis.grid(True, alpha=0.3)

    fig.suptitle("Connect4: MLP DQN vs CNN DQN Comparison\n"
                 "(95% Wilson CIs shown)", fontsize=11)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def _print_results(mlp_vs_def, cnn_vs_def, head2head):
    def _sig(p):
        if p < 0.001: return "***"
        if p < 0.01:  return "**"
        if p < 0.05:  return "*"
        return "ns"

    z1, p1 = _two_proportion_z_test(
        mlp_vs_def["agent1_wins"], mlp_vs_def["total_games"],
        cnn_vs_def["agent1_wins"], cnn_vs_def["total_games"])

    print(f"\n{'='*65}")
    print("  Connect4: MLP DQN vs CNN DQN")
    print(f"{'='*65}")
    print(f"  {'Metric':<30} {'MLP DQN':>10} {'CNN DQN':>10}")
    print("  " + "-" * 52)
    for label, key in [("Win rate vs Default", "agent1_win_rate"),
                       ("Draw rate vs Default", "draw_rate"),
                       ("Loss rate vs Default", "agent2_win_rate")]:
        print(f"  {label:<30} "
              f"{mlp_vs_def[key]*100:>9.1f}% "
              f"{cnn_vs_def[key]*100:>9.1f}%")
    print(f"\n  MLP CI95: {mlp_vs_def['agent1_win_ci95']}")
    print(f"  CNN CI95: {cnn_vs_def['agent1_win_ci95']}")
    print(f"\n  Win-rate diff z-test: z={z1:.3f}, p={p1:.4f} {_sig(p1)}")

    z2, p2 = _two_proportion_z_test(
        head2head["agent1_wins"], head2head["total_games"],
        head2head["agent2_wins"], head2head["total_games"])
    print(f"\n  Head-to-head (MLP vs CNN, {head2head['total_games']} games):")
    print(f"    MLP wins: {head2head['agent1_wins']} ({head2head['agent1_win_rate']*100:.1f}%)")
    print(f"    CNN wins: {head2head['agent2_wins']} ({head2head['agent2_win_rate']*100:.1f}%)")
    print(f"    Draws:    {head2head['draws']}  ({head2head['draw_rate']*100:.1f}%)")
    print(f"    z={z2:.3f}, p={p2:.4f} {_sig(p2)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="MLP vs CNN DQN comparison for Connect4")
    parser.add_argument("--n-games",      type=int, default=200)
    parser.add_argument("--train-mlp",    action="store_true",
                        help="Train MLP DQN from scratch")
    parser.add_argument("--train-both",   action="store_true",
                        help="Train both MLP and CNN from scratch")
    parser.add_argument("--mlp-episodes", type=int, default=8000)
    parser.add_argument("--cnn-episodes", type=int, default=8000)
    parser.add_argument("--mlp-path",     default="models/dqn_connect4_mlp.pt")
    parser.add_argument("--cnn-path",     default="models/dqn_connect4.pt")
    args = parser.parse_args()

    os.makedirs("models",  exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("plots",   exist_ok=True)

    # --- Build / load CNN agent ---
    if args.train_both:
        cnn_agent = _train_dqn(args.cnn_episodes, use_cnn=True,
                               save_path=args.cnn_path)
    elif os.path.exists(args.cnn_path):
        cnn_agent = DQNAgent(state_size=42, action_size=7,
                             hidden_sizes=(256, 256),
                             use_cnn=True, board_shape=(6, 7), epsilon=0.0)
        cnn_agent.load(args.cnn_path)
        cnn_agent.epsilon = 0.0
        print(f"  Loaded CNN DQN from {args.cnn_path}")
    else:
        print(f"  [error] CNN model not found at {args.cnn_path}. "
              f"Train with --train-both or supply the file.")
        sys.exit(1)

    # --- Build / load MLP agent ---
    if args.train_mlp or args.train_both:
        mlp_agent = _train_dqn(args.mlp_episodes, use_cnn=False,
                               save_path=args.mlp_path)
    elif os.path.exists(args.mlp_path):
        mlp_agent = DQNAgent(state_size=42, action_size=7,
                             hidden_sizes=(256, 256),
                             use_cnn=False, epsilon=0.0)
        mlp_agent.load(args.mlp_path)
        mlp_agent.epsilon = 0.0
        print(f"  Loaded MLP DQN from {args.mlp_path}")
    else:
        print(f"  [warn] MLP model not found at {args.mlp_path}. "
              f"Training from scratch for {args.mlp_episodes} episodes...")
        mlp_agent = _train_dqn(args.mlp_episodes, use_cnn=False,
                               save_path=args.mlp_path)

    opponent = DefaultOpponent()

    print(f"\n  Evaluating vs DefaultOpponent ({args.n_games} games each)...")
    mlp_vs_def = evaluate_agents(Connect4, mlp_agent, opponent,
                                 n_games=args.n_games,
                                 agent1_name="MLP DQN",
                                 agent2_name="DefaultOpponent")
    print(f"    MLP: {mlp_vs_def['agent1_win_rate']*100:.1f}% wins")

    cnn_vs_def = evaluate_agents(Connect4, cnn_agent, opponent,
                                 n_games=args.n_games,
                                 agent1_name="CNN DQN",
                                 agent2_name="DefaultOpponent")
    print(f"    CNN: {cnn_vs_def['agent1_win_rate']*100:.1f}% wins")

    print(f"\n  Head-to-head: MLP vs CNN ({args.n_games} games)...")
    head2head = evaluate_agents(Connect4, mlp_agent, cnn_agent,
                                n_games=args.n_games,
                                agent1_name="MLP DQN",
                                agent2_name="CNN DQN")

    _print_results(mlp_vs_def, cnn_vs_def, head2head)

    out = {
        "mlp_vs_default": {k: v for k, v in mlp_vs_def.items()
                           if k != "game_lengths"},
        "cnn_vs_default": {k: v for k, v in cnn_vs_def.items()
                           if k != "game_lengths"},
        "head_to_head":   {k: v for k, v in head2head.items()
                           if k != "game_lengths"},
    }
    out_path = "results/mlp_vs_cnn_connect4.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Results saved: {out_path}")

    _plot(mlp_vs_def, cnn_vs_def, head2head,
          "plots/connect4_mlp_vs_cnn.png")


if __name__ == "__main__":
    main()
