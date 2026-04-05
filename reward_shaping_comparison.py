"""
Reward shaping ablation: compare DQN with and without potential-based
reward shaping (Ng et al. 1999) on Connect4.

Note: TicTacToe is excluded because its heuristic_score always returns 0,
making reward shaping a provable no-op on that game (documented in
utils/training.py).  Connect4 is the meaningful test case.

The shaping bonus is:
    F(s, a, s') = SHAPING_SCALE * (gamma * Phi(s') - Phi(s))
where Phi = heuristic_score(agent_player).

Results are saved to results/reward_shaping_comparison.json.
Plots are saved to plots/connect4_shaping_curves.png and
plots/connect4_shaping_bar.png.

Checkpointing / Resume
-----------------------
Progress is saved after every evaluation checkpoint.  Re-run the same
command to resume after interruption.

Usage
-----
    python reward_shaping_comparison.py
    python reward_shaping_comparison.py --episodes 50000 --seed 42
    python reward_shaping_comparison.py --reset    # clear checkpoints
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from games.connect4 import Connect4
from agents.dqn import DQNAgent
from agents.default_opponent import DefaultOpponent, RandomAgent
from utils.training import train_episode_dqn
from utils.evaluation import evaluate_agents, _two_proportion_z_test, _wilson_ci

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# Variants: (label, reward_shaping flag)
SHAPING_VARIANTS = [
    ("No Shaping (baseline)", False),
    ("With Shaping",          True),
]
_COLORS = ["#e74c3c", "#2ecc71"]

# ---- Checkpoint helpers ------------------------------------------------

def _ckpt_agent_path(label: str) -> str:
    safe = label.replace(" ", "_").replace("(", "").replace(")", "")
    return f"models/shaping_ckpt_{safe}.pt"

def _ckpt_hist_path(label: str) -> str:
    safe = label.replace(" ", "_").replace("(", "").replace(")", "")
    return f"results/shaping_partial_{safe}.json"

def _partial_all_path() -> str:
    return "results/shaping_partial_all.json"


# ---- Training ----------------------------------------------------------

def train_shaping_variant(
    label: str,
    use_shaping: bool,
    n_episodes: int,
    curriculum_switch: int,
    eval_every: int,
    eval_games: int,
    seed: int,
    quiet: bool,
) -> dict:
    """Train one reward-shaping variant with curriculum, checkpoint/resume."""
    np.random.seed(seed)
    import random as _r; _r.seed(seed)
    try:
        import torch as _t; _t.manual_seed(seed)
    except ImportError:
        pass

    agent = DQNAgent(
        state_size=Connect4.STATE_SIZE,
        action_size=Connect4.N_ACTIONS,
        hidden_sizes=(256, 256),
        lr=1e-3,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9999,
        batch_size=64,
        buffer_capacity=50_000,
        min_buffer_size=1_000,
        target_update_freq=1000,
        use_double_dqn=True,
        use_dueling=True,
        use_per=True,
        tau=0.005,
        use_cnn=True,
        board_shape=(6, 7),
        n_step=1,
    )

    ckpt_agent = _ckpt_agent_path(label)
    ckpt_hist  = _ckpt_hist_path(label)

    history = {
        "label": label,
        "use_shaping": use_shaping,
        "eval_games": eval_games,
        "checkpoints": [],
        "win_rates": [],
        "draw_rates": [],
        "loss_rates": [],
        "eval_wins": [],
        "avg_losses": [],
    }
    start_ep = 1
    curriculum_switched = False

    if os.path.exists(ckpt_hist) and os.path.exists(ckpt_agent):
        with open(ckpt_hist) as f:
            saved = json.load(f)
        if saved.get("checkpoints"):
            history = saved
            agent.load(ckpt_agent)
            start_ep = history["checkpoints"][-1] + 1
            # Restore curriculum state
            if start_ep > curriculum_switch:
                curriculum_switched = True
            print(
                f"    [resume] Loaded checkpoint at ep {history['checkpoints'][-1]} "
                f"(win={history['win_rates'][-1]:.3f}), continuing from ep {start_ep}"
            )
    elif os.path.exists(ckpt_hist) or os.path.exists(ckpt_agent):
        print(f"    [warn] Incomplete checkpoint for '{label}', starting fresh.")

    if start_ep > n_episodes:
        history.setdefault("final_win_rate", history["win_rates"][-1] if history["win_rates"] else 0.0)
        history.setdefault("final_wins",     history["eval_wins"][-1]  if history["eval_wins"]  else 0)
        history.setdefault("training_time_s", 0.0)
        return history

    game = Connect4()
    recent_losses = []
    start_time = time.time()

    # Phase 1: random opponent; Phase 2: DefaultOpponent after curriculum_switch
    train_opp = RandomAgent()
    eval_opp  = DefaultOpponent()

    for ep in range(start_ep, n_episodes + 1):
        # Curriculum switch
        if not curriculum_switched and ep > curriculum_switch:
            curriculum_switched = True
            train_opp = DefaultOpponent()
            if not quiet:
                print(f"\n    [Curriculum] Ep {ep}: switched to DefaultOpponent\n", flush=True)

        cur_player = 1 if ep % 2 == 1 else 2
        loss = train_episode_dqn(
            agent, train_opp, game,
            agent_player=cur_player,
            replay_freq=4,
            reward_shaping=use_shaping,
        )
        if loss is not None:
            recent_losses.append(loss)

        if ep % eval_every == 0:
            old_eps = agent.epsilon
            agent.epsilon = 0.0
            stats = evaluate_agents(
                game_factory=Connect4,
                agent1=agent,
                agent2=eval_opp,
                n_games=eval_games,
            )
            agent.epsilon = old_eps

            history["checkpoints"].append(ep)
            history["win_rates"].append(stats["agent1_win_rate"])
            history["draw_rates"].append(stats["draw_rate"])
            history["loss_rates"].append(stats["agent2_win_rate"])
            history["eval_wins"].append(stats["agent1_wins"])
            history["avg_losses"].append(
                float(np.mean(recent_losses)) if recent_losses else 0.0
            )
            recent_losses.clear()

            os.makedirs("models", exist_ok=True)
            os.makedirs("results", exist_ok=True)
            agent.save(ckpt_agent)
            with open(ckpt_hist, "w") as f:
                json.dump(history, f, indent=2)

            if not quiet:
                phase = "[phase2-default]" if curriculum_switched else "[phase1-random]"
                elapsed = time.time() - start_time
                wr = stats["agent1_win_rate"]
                print(
                    f"    [{ep:>{len(str(n_episodes))}}/{n_episodes}] "
                    f"win={wr:.3f}  eps={agent.epsilon:.4f}  {elapsed:.0f}s  "
                    f"{phase}  [ckpt saved]",
                    flush=True,
                )

    history["final_win_rate"]  = history["win_rates"][-1] if history["win_rates"] else 0.0
    history["final_wins"]      = history["eval_wins"][-1] if history["eval_wins"] else 0
    history["training_time_s"] = time.time() - start_time

    for path in (ckpt_agent, ckpt_hist):
        try:
            os.remove(path)
        except OSError:
            pass

    return history


# ---- Plots -------------------------------------------------------------

def _plot_curves(histories, save_path):
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    for (label, _), color in zip(SHAPING_VARIANTS, _COLORS):
        h = histories.get(label)
        if not h or not h["checkpoints"]:
            continue
        ax.plot(h["checkpoints"], h["win_rates"], label=label, color=color, linewidth=2.2)
        ax.plot(h["checkpoints"], h["draw_rates"],
                color=color, linewidth=0.8, linestyle="--", alpha=0.45)
    ax.set_title(
        "Connect4 DQN -- Reward Shaping Comparison (Win Rate vs DefaultOpponent)\n"
        "(solid = win rate, dashed = draw rate; curriculum: Random->Default at ep 25k)",
        fontsize=10,
    )
    ax.set_xlabel("Training Episodes")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def _plot_bar(histories, save_path):
    if not HAS_MPL:
        return
    names, wrs, lo_errs, hi_errs = [], [], [], []
    for label, _ in SHAPING_VARIANTS:
        h = histories.get(label)
        if not h:
            continue
        wr   = h["final_win_rate"]
        n_ev = h.get("eval_games", 200)
        wins = h.get("final_wins", round(wr * n_ev))
        lo, hi = _wilson_ci(wins, n_ev)
        names.append(label)
        wrs.append(wr)
        lo_errs.append(max(0.0, wr - lo))
        hi_errs.append(max(0.0, hi - wr))

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(x, wrs, color=_COLORS[:len(names)], alpha=0.85, zorder=3)
    ax.errorbar(x, wrs, yerr=[lo_errs, hi_errs],
                fmt="none", color="black", capsize=5, linewidth=1.5, zorder=4)
    for bar, wr in zip(bars, wrs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{wr:.3f}", ha="center", va="bottom", fontsize=11)
    ax.set_title(
        "Connect4 DQN -- Reward Shaping: Final Win Rate vs DefaultOpponent\n"
        "(error bars = 95% Wilson CI)",
        fontsize=10,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("Win Rate")
    ax.set_ylim(0, 1.15)
    ax.yaxis.grid(True, alpha=0.3, zorder=0)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---- Summary -----------------------------------------------------------

def _print_summary(histories, eval_games):
    baseline_label = SHAPING_VARIANTS[0][0]
    baseline_h = histories.get(baseline_label)
    baseline_eval_games = baseline_h.get("eval_games", eval_games) if baseline_h else eval_games
    baseline_wins = (
        baseline_h.get("final_wins", round(baseline_h["final_win_rate"] * baseline_eval_games))
        if baseline_h else 0
    )

    print(f"\n  {'-'*72}")
    print(f"  {'Variant':<26} {'Win Rate':>10} {'95% CI':>16}  {'z':>8}  {'p':>8}  {'sig':>4}")
    print(f"  {'-'*72}")

    for label, _ in SHAPING_VARIANTS:
        h = histories.get(label)
        if not h:
            continue
        wr   = h["final_win_rate"]
        n_ev = h.get("eval_games", eval_games)
        wins = h.get("final_wins", round(wr * n_ev))
        lo, hi = _wilson_ci(wins, n_ev)

        if label == baseline_label:
            print(f"  {label:<26} {wr:>10.3f} [{lo:.3f}, {hi:.3f}]  {'(baseline)':>8}")
        else:
            z, p = _two_proportion_z_test(baseline_wins, baseline_eval_games, wins, n_ev)
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
            print(f"  {label:<26} {wr:>10.3f} [{lo:.3f}, {hi:.3f}]  {z:>+8.2f}  {p:>8.4f}  {sig:>4}")

    print(f"  {'-'*72}")
    print(f"  (* p<0.05  ** p<0.01  *** p<0.001  ns = not significant vs no-shaping baseline)")
    print(f"\n  [Note] Reward shaping on TicTacToe is a provable no-op (heuristic_score=0).")
    print(f"         Connect4 is the meaningful test case (2-/3-in-a-row + center heuristic).")


# ---- Main --------------------------------------------------------------

def run_comparison(n_episodes, curriculum_switch, eval_every, eval_games, seed, quiet):
    all_histories = {}
    partial_path = _partial_all_path()

    if os.path.exists(partial_path):
        with open(partial_path) as f:
            loaded = json.load(f)
        for lbl, h in loaded.items():
            stored_eg = h.get("eval_games")
            if stored_eg is not None and stored_eg != eval_games:
                print(f"  [warn] Discarding stale '{lbl}' (eval_games mismatch), retraining.")
            else:
                all_histories[lbl] = h
        if all_histories:
            print(f"  [resume] Already completed: {list(all_histories.keys())}")

    for i, (label, use_shaping) in enumerate(SHAPING_VARIANTS):
        if label in all_histories:
            print(f"\n  [{i+1}/{len(SHAPING_VARIANTS)}] {label}  -- skipped (already done)")
            continue

        print(f"\n  [{i+1}/{len(SHAPING_VARIANTS)}] {label}", flush=True)
        h = train_shaping_variant(
            label=label,
            use_shaping=use_shaping,
            n_episodes=n_episodes,
            curriculum_switch=curriculum_switch,
            eval_every=eval_every,
            eval_games=eval_games,
            seed=seed,
            quiet=quiet,
        )
        all_histories[label] = h
        print(
            f"    Done -- final win rate: {h['final_win_rate']:.3f}  ({h['training_time_s']:.0f}s)",
            flush=True,
        )

        os.makedirs("results", exist_ok=True)
        with open(partial_path, "w") as f:
            json.dump(all_histories, f, indent=2)

    return all_histories


def main():
    p = argparse.ArgumentParser(
        description="Reward shaping comparison on Connect4 DQN. "
                    "Re-run same command to resume after interruption."
    )
    p.add_argument("--episodes",          type=int,   default=50_000)
    p.add_argument("--curriculum-switch", type=int,   default=25_000)
    p.add_argument("--eval-every",        type=int,   default=5_000)
    p.add_argument("--eval-games",        type=int,   default=200)
    p.add_argument("--seed",              type=int,   default=42)
    p.add_argument("--quiet",             action="store_true")
    p.add_argument("--reset",             action="store_true",
                   help="Clear all checkpoints and start fresh.")
    args = p.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("plots",   exist_ok=True)
    os.makedirs("models",  exist_ok=True)

    if args.reset:
        print("  [--reset] Clearing reward shaping checkpoints.")
        for label, _ in SHAPING_VARIANTS:
            for path in [_ckpt_agent_path(label), _ckpt_hist_path(label), _partial_all_path()]:
                if os.path.exists(path):
                    os.remove(path)
                    print(f"    Removed {path}")

    print("=" * 60)
    print("  Reward Shaping Comparison -- Connect4 DQN")
    print(f"  Episodes per variant : {args.episodes:,}")
    print(f"  Curriculum switch    : ep {args.curriculum_switch:,}")
    print(f"  Seed                 : {args.seed}")
    print("=" * 60)

    histories = run_comparison(
        n_episodes=args.episodes,
        curriculum_switch=args.curriculum_switch,
        eval_every=args.eval_every,
        eval_games=args.eval_games,
        seed=args.seed,
        quiet=args.quiet,
    )

    _print_summary(histories, args.eval_games)

    final_path = "results/reward_shaping_comparison.json"
    with open(final_path, "w") as f:
        json.dump(histories, f, indent=2)
    print(f"\n  Results saved to {final_path}")

    partial_path = _partial_all_path()
    if os.path.exists(partial_path):
        os.remove(partial_path)

    _plot_curves(histories, "plots/connect4_shaping_curves.png")
    _plot_bar(histories,    "plots/connect4_shaping_bar.png")

    print("\nReward shaping comparison complete.")


if __name__ == "__main__":
    main()
