"""
N-step return ablation: compare n=1, n=3, n=5 DQN on TicTacToe and Connect4.

Holds all other hyperparameters constant and only varies the n-step horizon.
Answers the key research question: does multi-step bootstrapping actually help?

Results are saved to results/nstep_comparison_<game>.json.
Plots are saved to plots/<game>_nstep_curves.png and <game>_nstep_bar.png.

Checkpointing / Resume
----------------------
Progress is saved after every evaluation checkpoint.  If training is
interrupted (Ctrl-C, disconnect, crash), simply re-run the same command
and it will skip completed variants and resume the interrupted one from
its last saved evaluation point.

Checkpoint files (auto-created, safe to delete after completion):
  models/nstep_ckpt_<game>_n<N>.pt          — agent weights for variant n=N
  results/nstep_partial_<game>_n<N>.json    — partial history for variant n=N
  results/nstep_partial_<game>.json         — completed variants so far

Usage
-----
    # TicTacToe (fast, ~20 min for all 3 variants)
    python nstep_comparison.py --game tictactoe --episodes 50000

    # Connect4
    python nstep_comparison.py --game connect4 --episodes 100000

    # Both games
    python nstep_comparison.py --game all --episodes 50000

    # Quick smoke-test
    python nstep_comparison.py --game tictactoe --episodes 3000 --eval-every 1000

    # Resume after interruption — just re-run the same command:
    python nstep_comparison.py --game tictactoe --episodes 50000
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from games.tictactoe import TicTacToe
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

# Variants: (label, n_step value)
N_STEP_VARIANTS = [
    ("n=1 (standard)", 1),
    ("n=3 (3-step)",   3),
    ("n=5 (5-step)",   5),
]
_COLORS = ["#e74c3c", "#2ecc71", "#3498db"]

# ---- Checkpoint path helpers -------------------------------------------

def _ckpt_agent_path(game_name: str, n: int) -> str:
    return f"models/nstep_ckpt_{game_name}_n{n}.pt"

def _ckpt_hist_path(game_name: str, n: int) -> str:
    return f"results/nstep_partial_{game_name}_n{n}.json"

def _partial_all_path(game_name: str) -> str:
    return f"results/nstep_partial_{game_name}.json"


# ---- Training ----------------------------------------------------------

def train_nstep_variant(
    label: str,
    n_step: int,
    game_name: str,
    n_episodes: int,
    eval_every: int,
    eval_games: int,
    seed: int,
    quiet: bool,
    curriculum_switch: int = 0,
) -> dict:
    """Train one n-step DQN variant, with checkpoint/resume support.

    For Connect4, curriculum_switch > 0 enables curriculum learning:
    train vs RandomAgent for the first curriculum_switch episodes, then
    switch to DefaultOpponent.  This mirrors the training setup used for
    the main Connect4 DQN model and ensures the comparison is meaningful.
    """
    np.random.seed(seed)
    import random as _r; _r.seed(seed)
    try:
        import torch as _t; _t.manual_seed(seed)
    except ImportError:
        pass

    if game_name == "tictactoe":
        GameClass    = TicTacToe
        state_size   = TicTacToe.STATE_SIZE
        action_size  = TicTacToe.N_ACTIONS
        hidden_sizes = (128, 64)
        target_upd   = 500
        eps_decay    = 0.9995
        eval_opp     = DefaultOpponent()
        replay_freq  = 4
        # TicTacToe: train directly vs DefaultOpponent (no curriculum needed)
        train_opp    = DefaultOpponent()
        curriculum_switch = 0
    else:
        GameClass    = Connect4
        state_size   = Connect4.STATE_SIZE
        action_size  = Connect4.N_ACTIONS
        hidden_sizes = (256, 256)
        target_upd   = 1000
        eps_decay    = 0.9999
        eval_opp     = DefaultOpponent()
        replay_freq  = 4
        # Connect4: use curriculum (Random -> Default) if switch > 0
        train_opp    = RandomAgent() if curriculum_switch > 0 else DefaultOpponent()

    agent = DQNAgent(
        state_size=state_size,
        action_size=action_size,
        hidden_sizes=hidden_sizes,
        lr=1e-3,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=eps_decay,
        batch_size=64,
        buffer_capacity=50_000,
        min_buffer_size=1_000,
        target_update_freq=target_upd,
        use_double_dqn=True,
        use_dueling=True,
        use_per=True,
        tau=0.005,
        n_step=n_step,
    )

    # ---- Resume from checkpoint if available ---------------------------
    ckpt_agent = _ckpt_agent_path(game_name, n_step)
    ckpt_hist  = _ckpt_hist_path(game_name, n_step)

    history = {
        "n_step": n_step,
        "eval_games": eval_games,
        "curriculum_switch": curriculum_switch,
        "checkpoints": [],
        "win_rates": [],
        "draw_rates": [],
        "loss_rates": [],
        "eval_wins": [],
        "avg_losses": [],
    }
    start_ep = 1
    curriculum_switched = (curriculum_switch == 0)  # already switched if no curriculum

    if os.path.exists(ckpt_hist) and os.path.exists(ckpt_agent):
        with open(ckpt_hist) as f:
            saved = json.load(f)
        # Only resume if the saved history used the same total episode target
        if saved.get("checkpoints"):
            history = saved
            agent.load(ckpt_agent)
            start_ep = history["checkpoints"][-1] + 1
            if start_ep > curriculum_switch and curriculum_switch > 0:
                curriculum_switched = True
                train_opp = DefaultOpponent()
            print(
                f"    [resume] Loaded checkpoint at ep {history['checkpoints'][-1]} "
                f"(win={history['win_rates'][-1]:.3f}), continuing from ep {start_ep}"
            )
    elif os.path.exists(ckpt_hist) or os.path.exists(ckpt_agent):
        # Partial state — safer to restart this variant
        print(f"    [warn] Incomplete checkpoint for n={n_step}, starting fresh.")

    if start_ep > n_episodes:
        print(f"    Already complete ({n_episodes} episodes done).")
        history.setdefault("final_win_rate", history["win_rates"][-1] if history["win_rates"] else 0.0)
        history.setdefault("final_wins",     history["eval_wins"][-1]  if history["eval_wins"]  else 0)
        history.setdefault("training_time_s", 0.0)
        return history

    # ---- Training loop -------------------------------------------------
    game = GameClass()
    recent_losses = []
    start_time = time.time()

    for ep in range(start_ep, n_episodes + 1):
        # Curriculum switch for Connect4
        if not curriculum_switched and curriculum_switch > 0 and ep > curriculum_switch:
            curriculum_switched = True
            train_opp = DefaultOpponent()
            if not quiet:
                print(f"\n    [Curriculum] Ep {ep}: switched to DefaultOpponent\n", flush=True)

        cur_player = 1 if ep % 2 == 1 else 2
        loss = train_episode_dqn(
            agent, train_opp, game,
            agent_player=cur_player,
            replay_freq=replay_freq,
        )
        if loss is not None:
            recent_losses.append(loss)

        if ep % eval_every == 0:
            old_eps = agent.epsilon
            agent.epsilon = 0.0
            stats = evaluate_agents(
                game_factory=GameClass,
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

            # ---- Save checkpoint after every eval ----------------------
            os.makedirs("models", exist_ok=True)
            os.makedirs("results", exist_ok=True)
            agent.save(ckpt_agent)
            with open(ckpt_hist, "w") as f:
                json.dump(history, f, indent=2)

            if not quiet:
                elapsed = time.time() - start_time
                wr = stats["agent1_win_rate"]
                phase = ""
                if curriculum_switch > 0:
                    phase = " [phase2-default]" if curriculum_switched else " [phase1-random]"
                print(
                    f"    [{ep:>{len(str(n_episodes))}}/{n_episodes}] "
                    f"win={wr:.3f}  eps={agent.epsilon:.4f}  {elapsed:.0f}s{phase}  [ckpt saved]",
                    flush=True,
                )

    history["final_win_rate"]  = history["win_rates"][-1] if history["win_rates"] else 0.0
    history["final_wins"]      = history["eval_wins"][-1] if history["eval_wins"] else 0
    history["training_time_s"] = time.time() - start_time

    # Remove per-variant checkpoint files now that the variant is complete
    for path in (ckpt_agent, ckpt_hist):
        try:
            os.remove(path)
        except OSError:
            pass

    return history


# ---- Plot helpers -------------------------------------------------------

def _plot_curves(game_name, histories, save_path):
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    for (label, _), color in zip(N_STEP_VARIANTS, _COLORS):
        h = histories.get(label)
        if not h or not h["checkpoints"]:
            continue
        ax.plot(h["checkpoints"], h["win_rates"],
                label=label, color=color, linewidth=2.2)
        ax.plot(h["checkpoints"], h["draw_rates"],
                color=color, linewidth=0.8, linestyle="--", alpha=0.45)
    game_title = game_name.replace("tictactoe", "TicTacToe").replace("connect4", "Connect4")
    ax.set_title(
        f"{game_title} -- N-step DQN Comparison (Win Rate vs DefaultOpponent)\n"
        f"(solid = win rate, dashed = draw rate; all other hyperparams held constant)",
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


def _plot_bar(game_name, histories, save_path, eval_games):
    if not HAS_MPL:
        return
    names, wrs, lo_errs, hi_errs = [], [], [], []
    for label, _ in N_STEP_VARIANTS:
        h = histories.get(label)
        if not h:
            continue
        wr   = h["final_win_rate"]
        n_ev = h.get("eval_games", eval_games)
        wins = h.get("final_wins", round(wr * n_ev))
        lo, hi = _wilson_ci(wins, n_ev)
        names.append(label)
        wrs.append(wr)
        lo_errs.append(max(0.0, wr - lo))
        hi_errs.append(max(0.0, hi - wr))

    x = np.arange(len(names))
    colors = _COLORS[: len(names)]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(x, wrs, color=colors, alpha=0.85, zorder=3)
    ax.errorbar(x, wrs, yerr=[lo_errs, hi_errs],
                fmt="none", color="black", capsize=5, linewidth=1.5, zorder=4)
    for bar, wr in zip(bars, wrs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{wr:.3f}", ha="center", va="bottom", fontsize=10)
    game_title = game_name.replace("tictactoe", "TicTacToe").replace("connect4", "Connect4")
    ax.set_title(
        f"{game_title} -- N-step DQN: Final Win Rate vs DefaultOpponent\n"
        f"(error bars = 95% Wilson CI)",
        fontsize=10,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Win Rate")
    ax.set_ylim(0, 1.15)
    ax.yaxis.grid(True, alpha=0.3, zorder=0)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---- Summary table ------------------------------------------------------

def _print_summary(game_name, histories, eval_games):
    baseline_label = N_STEP_VARIANTS[0][0]
    baseline_h = histories.get(baseline_label)
    baseline_eval_games = baseline_h.get("eval_games", eval_games) if baseline_h else eval_games
    baseline_wins = (
        baseline_h.get("final_wins", round(baseline_h["final_win_rate"] * baseline_eval_games))
        if baseline_h else 0
    )

    print(f"\n  {'-'*78}")
    print(f"  {'Variant':<22} {'Win Rate':>10} {'95% CI':>16}  {'z vs n=1':>10}  {'p':>8}  {'sig':>4}")
    print(f"  {'-'*78}")

    for label, _ in N_STEP_VARIANTS:
        h = histories.get(label)
        if not h:
            continue
        wr   = h["final_win_rate"]
        n_ev = h.get("eval_games", eval_games)
        wins = h.get("final_wins", round(wr * n_ev))
        lo, hi = _wilson_ci(wins, n_ev)

        if label == baseline_label:
            print(f"  {label:<22} {wr:>10.3f} [{lo:.3f}, {hi:.3f}]  {'(baseline)':>10}")
        else:
            z, p = _two_proportion_z_test(baseline_wins, baseline_eval_games, wins, n_ev)
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
            print(f"  {label:<22} {wr:>10.3f} [{lo:.3f}, {hi:.3f}]  {z:>+10.2f}  {p:>8.4f}  {sig:>4}")

    print(f"  {'-'*78}")
    print(f"  (* p<0.05  ** p<0.01  *** p<0.001  ns = not significant vs n=1 baseline)")


# ---- Per-game runner ---------------------------------------------------

def run_comparison(game_name, n_episodes, eval_every, eval_games, seed, quiet,
                   curriculum_switch=0):
    all_histories = {}
    partial_path = _partial_all_path(game_name)

    # Load any already-completed variants
    if os.path.exists(partial_path):
        with open(partial_path) as f:
            loaded = json.load(f)
        # Discard variants whose eval_games don't match the current setting
        for lbl, h in loaded.items():
            stored_eg = h.get("eval_games")
            if stored_eg is not None and stored_eg != eval_games:
                print(
                    f"  [warn] Discarding stale '{lbl}' (stored eval_games={stored_eg}, "
                    f"current={eval_games}) — will retrain."
                )
            else:
                all_histories[lbl] = h
        if all_histories:
            print(f"  [resume] Already completed: {list(all_histories.keys())}")

    for i, (label, n) in enumerate(N_STEP_VARIANTS):
        if label in all_histories:
            print(f"\n  [{i+1}/{len(N_STEP_VARIANTS)}] {label}  -- skipped (already done)")
            continue

        print(f"\n  [{i+1}/{len(N_STEP_VARIANTS)}] {label}", flush=True)
        h = train_nstep_variant(
            label=label,
            n_step=n,
            game_name=game_name,
            n_episodes=n_episodes,
            eval_every=eval_every,
            eval_games=eval_games,
            seed=seed,
            quiet=quiet,
            curriculum_switch=curriculum_switch,
        )
        all_histories[label] = h
        print(
            f"    Done -- final win rate: {h['final_win_rate']:.3f}  ({h['training_time_s']:.0f}s)",
            flush=True,
        )

        # Save all completed variants after each finishes
        os.makedirs("results", exist_ok=True)
        with open(partial_path, "w") as f:
            json.dump(all_histories, f, indent=2)

    return all_histories


# ---- Main --------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="N-step return comparison: n=1 vs n=3 vs n=5 DQN. "
                    "Re-run the same command to resume after interruption."
    )
    p.add_argument("--game", choices=["tictactoe", "connect4", "all"], default="tictactoe")
    p.add_argument("--episodes",          type=int, default=50_000)
    p.add_argument("--eval-every",        type=int, default=5_000)
    p.add_argument("--eval-games",        type=int, default=200)
    p.add_argument("--seed",              type=int, default=42)
    p.add_argument("--curriculum-switch", type=int, default=0,
                   help="Connect4: switch from Random to DefaultOpponent at this episode "
                        "(0 = no curriculum, train vs DefaultOpponent throughout).")
    p.add_argument("--quiet",      action="store_true")
    p.add_argument(
        "--reset", action="store_true",
        help="Ignore existing checkpoints and start from scratch.",
    )
    args = p.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("plots",   exist_ok=True)
    os.makedirs("models",  exist_ok=True)

    if args.reset:
        print("  [--reset] Clearing all nstep checkpoints for a fresh run.")
        games_to_clear = ["tictactoe", "connect4"] if args.game == "all" else [args.game]
        for gn in games_to_clear:
            for f in [_partial_all_path(gn)] + [
                _ckpt_agent_path(gn, n) for _, n in N_STEP_VARIANTS
            ] + [
                _ckpt_hist_path(gn, n) for _, n in N_STEP_VARIANTS
            ]:
                if os.path.exists(f):
                    os.remove(f)
                    print(f"    Removed {f}")

    games = ["tictactoe", "connect4"] if args.game == "all" else [args.game]

    for game_name in games:
        game_title = game_name.replace("tictactoe", "TicTacToe").replace("connect4", "Connect4")
        # Auto-set curriculum switch for Connect4 if not explicitly provided
        curriculum_switch = args.curriculum_switch
        if game_name == "connect4" and curriculum_switch == 0:
            curriculum_switch = args.episodes // 2   # default: switch halfway
            print(f"  [Connect4] Auto-setting curriculum switch to ep {curriculum_switch:,}")

        print(f"\n{'='*60}")
        print(f"  N-step DQN Comparison -- {game_title}")
        print(f"  Episodes per variant : {args.episodes:,}")
        print(f"  Seed                 : {args.seed}")
        if game_name == "connect4":
            print(f"  Curriculum switch    : ep {curriculum_switch:,}")
        print(f"  Checkpoints saved to : models/nstep_ckpt_{game_name}_n*.pt")
        print("=" * 60)

        histories = run_comparison(
            game_name=game_name,
            n_episodes=args.episodes,
            eval_every=args.eval_every,
            eval_games=args.eval_games,
            seed=args.seed,
            quiet=args.quiet,
            curriculum_switch=curriculum_switch,
        )

        _print_summary(game_name, histories, args.eval_games)

        # Save final results (canonical path)
        final_path = f"results/nstep_comparison_{game_name}.json"
        with open(final_path, "w") as f:
            json.dump(histories, f, indent=2)
        print(f"\n  Results saved to {final_path}")

        # Clean up partial file now that all variants are done
        partial_path = _partial_all_path(game_name)
        if os.path.exists(partial_path):
            os.remove(partial_path)

        _plot_curves(game_name, histories, f"plots/{game_name}_nstep_curves.png")
        _plot_bar(game_name, histories, f"plots/{game_name}_nstep_bar.png", args.eval_games)

    print("\nN-step comparison complete.")


if __name__ == "__main__":
    main()
