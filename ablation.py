"""
Empirical DQN ablation study.

Trains five DQN variants that differ by exactly one removed component from
the full architecture, holding all other hyperparameters constant:

  Full              — Double DQN + Dueling + PER + Soft-tau update  (all on)
  No Double DQN     — standard single-network target; reintroduces Q-value
                      overestimation bias (van Hasselt et al. 2016)
  No Dueling        — flat shared Q-network; loses the V/A decomposition
                      that helps in states where action choice doesn't matter
  No PER            — uniform replay buffer; loses the priority-weighted
                      sampling that focuses learning on informative transitions
  No Soft Update    — hard target-network copy every N steps instead of
                      Polyak averaging; produces less stable training curves

All variants use identical hyperparameters and random seeds so differences
in learning curves are attributable solely to the ablated component.

Results are saved to results/ablation_<game>.json.
Learning-curve and final-bar plots are saved to plots/.
Summary table includes two-proportion z-tests vs the Full baseline.

Checkpointing / Resume
----------------------
Progress is saved after every evaluation checkpoint within each variant,
and after each variant completes.  To resume after interruption (Ctrl-C,
disconnect, crash), simply re-run the exact same command.

Checkpoint files (auto-created, safe to delete after completion):
  models/ablation_ckpt_<game>_<variant>.pt       — agent weights mid-variant
  results/ablation_partial_<game>_<variant>.json  — partial history mid-variant
  results/ablation_partial_<game>.json            — completed variants so far

Usage
-----
    # TicTacToe (fast; ~20 min for all 5 variants at 20k episodes)
    python ablation.py --game tictactoe --episodes 20000

    # Connect4 (slower; ~90 min for all 5 variants at 20k episodes)
    python ablation.py --game connect4 --episodes 20000

    # Both games
    python ablation.py --game all --episodes 20000

    # Quick smoke-test (verify the script runs end-to-end)
    python ablation.py --game tictactoe --episodes 5000 --eval-every 1000

    # Resume after interruption — just re-run the same command:
    python ablation.py --game connect4 --episodes 20000

    # Start fresh, ignoring existing checkpoints:
    python ablation.py --game connect4 --episodes 20000 --reset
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
from utils.evaluation import evaluate_agents, _two_proportion_z_test

# ---------------------------------------------------------------------------
# Try importing matplotlib; plots are skipped gracefully if not available
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ---------------------------------------------------------------------------
# Variant definitions
# ---------------------------------------------------------------------------

# Each entry: (display_name, dict of kwargs that override DQNAgent defaults)
# The Full baseline uses all defaults (all improvements enabled).
ABLATION_VARIANTS = [
    (
        "Full",
        {},   # baseline: use_double_dqn=True, use_dueling=True, use_per=True, tau=0.005
    ),
    (
        "No Double DQN",
        {"use_double_dqn": False},
    ),
    (
        "No Dueling",
        {"use_dueling": False},
    ),
    (
        "No PER",
        {"use_per": False},
    ),
    (
        "No Soft Update",
        {"tau": 0.0},   # hard copy every target_update_freq steps
    ),
]

# Colors for the plot lines (one per variant)
_COLORS = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12", "#9b59b6"]


# ---------------------------------------------------------------------------
# Checkpoint path helpers
# ---------------------------------------------------------------------------

def _safe_name(variant_name: str) -> str:
    """Convert a variant name to a filename-safe string."""
    return variant_name.replace(" ", "_").replace("/", "").lower()


def _abl_ckpt_agent(game_name: str, variant_name: str) -> str:
    return f"models/ablation_ckpt_{game_name}_{_safe_name(variant_name)}.pt"


def _abl_ckpt_hist(game_name: str, variant_name: str) -> str:
    return f"results/ablation_partial_{game_name}_{_safe_name(variant_name)}.json"


def _abl_partial_all(game_name: str) -> str:
    return f"results/ablation_partial_{game_name}.json"


# ---------------------------------------------------------------------------
# Single-variant training
# ---------------------------------------------------------------------------

def train_variant(
    variant_name: str,
    dqn_overrides: dict,
    game_name: str,
    n_episodes: int,
    eval_every: int,
    eval_games: int,
    seed: int,
    quiet: bool,
) -> dict:
    """
    Train one DQN variant and return its history dict, with checkpoint/resume.

    Saves agent weights and partial history after every evaluation checkpoint.
    Re-running with the same arguments resumes from the last saved point.

    Returns
    -------
    dict with keys: checkpoints, win_rates, draw_rates, loss_rates,
                    avg_losses, eval_wins, final_win_rate, training_time_s
    """
    np.random.seed(seed)
    import random as _random; _random.seed(seed)
    try:
        import torch as _torch; _torch.manual_seed(seed)
    except ImportError:
        pass

    if game_name == "tictactoe":
        GameClass = TicTacToe
        state_size = TicTacToe.STATE_SIZE
        action_size = TicTacToe.N_ACTIONS
        hidden_sizes = (128, 64)
        target_update_freq = 500
        epsilon_decay = 0.9995
        opponent = DefaultOpponent()
        eval_opponent = DefaultOpponent()
        replay_freq = 4
    else:  # connect4
        GameClass = Connect4
        state_size = Connect4.STATE_SIZE
        action_size = Connect4.N_ACTIONS
        hidden_sizes = (256, 256)
        target_update_freq = 1000
        epsilon_decay = 0.9999
        opponent = RandomAgent()
        eval_opponent = DefaultOpponent()
        replay_freq = 4

    # Build agent — apply overrides on top of shared defaults
    agent_kwargs = dict(
        state_size=state_size,
        action_size=action_size,
        hidden_sizes=hidden_sizes,
        lr=1e-3,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=epsilon_decay,
        batch_size=64,
        buffer_capacity=50_000,
        min_buffer_size=1_000,
        target_update_freq=target_update_freq,
        use_double_dqn=True,
        use_dueling=True,
        use_per=True,
        tau=0.005,
    )
    # Connect4: use CNN backbone + n-step=1, matching the main trained model
    if game_name == "connect4":
        agent_kwargs["use_cnn"] = True
        agent_kwargs["board_shape"] = (6, 7)
        agent_kwargs["n_step"] = 1
    agent_kwargs.update(dqn_overrides)
    agent = DQNAgent(**agent_kwargs)

    # ---- Resume from checkpoint if available ---------------------------
    ckpt_agent = _abl_ckpt_agent(game_name, variant_name)
    ckpt_hist  = _abl_ckpt_hist(game_name, variant_name)

    history = {
        "checkpoints": [],
        "win_rates":   [],
        "draw_rates":  [],
        "loss_rates":  [],
        "avg_losses":  [],
        "eval_wins":   [],
    }
    start_ep = 1

    if os.path.exists(ckpt_hist) and os.path.exists(ckpt_agent):
        with open(ckpt_hist) as f:
            saved = json.load(f)
        if saved.get("checkpoints"):
            history  = saved
            agent.load(ckpt_agent)
            start_ep = history["checkpoints"][-1] + 1
            print(
                f"    [resume] Checkpoint at ep {history['checkpoints'][-1]} "
                f"(win={history['win_rates'][-1]:.3f}), continuing from ep {start_ep}"
            )

    if start_ep > n_episodes:
        print(f"    Already complete ({n_episodes} episodes done).")
        history.setdefault("final_win_rate", history["win_rates"][-1] if history["win_rates"] else 0.0)
        history.setdefault("training_time_s", 0.0)
        return history

    # ---- Training loop -------------------------------------------------
    game = GameClass()
    recent_losses = []
    start_time = time.time()
    # Curriculum for Connect4: switch from Random to DefaultOpponent at ep 25k
    curriculum_switch = n_episodes // 2 if game_name == "connect4" else None
    curriculum_switched = False

    for ep in range(start_ep, n_episodes + 1):
        if curriculum_switch and not curriculum_switched and ep > curriculum_switch:
            curriculum_switched = True
            opponent = DefaultOpponent()
            if not quiet:
                print(f"\n    [Curriculum] Ep {ep}: switched to DefaultOpponent\n")
        cur_player = 1 if ep % 2 == 1 else 2
        loss = train_episode_dqn(
            agent, opponent, game,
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
                agent2=eval_opponent,
                n_games=eval_games,
            )
            agent.epsilon = old_eps

            wr   = stats["agent1_win_rate"]
            dr   = stats["draw_rate"]
            lr_  = stats["agent2_win_rate"]
            avg_loss = float(np.mean(recent_losses)) if recent_losses else 0.0
            recent_losses.clear()

            history["checkpoints"].append(ep)
            history["win_rates"].append(wr)
            history["draw_rates"].append(dr)
            history["loss_rates"].append(lr_)
            history["avg_losses"].append(avg_loss)
            # Keep raw win counts so z-tests don't need approximation
            history.setdefault("eval_wins", []).append(stats["agent1_wins"])

            # ---- Save checkpoint after every eval ----------------------
            os.makedirs("models",   exist_ok=True)
            os.makedirs("results",  exist_ok=True)
            agent.save(ckpt_agent)
            with open(ckpt_hist, "w") as f:
                json.dump(history, f, indent=2)

            if not quiet:
                elapsed = time.time() - start_time
                print(
                    f"    [{ep:>{len(str(n_episodes))}}/{n_episodes}] "
                    f"win={wr:.3f} draw={dr:.3f} loss={lr_:.3f} | "
                    f"eps={agent.epsilon:.4f} | {elapsed:.0f}s  [ckpt saved]",
                    flush=True,
                )

    history["final_win_rate"]  = history["win_rates"][-1] if history["win_rates"] else 0.0
    history["training_time_s"] = time.time() - start_time

    # Remove per-variant checkpoint files now that this variant is done
    for path in (ckpt_agent, ckpt_hist):
        try:
            os.remove(path)
        except OSError:
            pass

    return history


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _plot_learning_curves(
    game_name: str,
    histories: dict,
    save_path: str,
) -> None:
    if not HAS_MPL:
        return

    fig, ax = plt.subplots(figsize=(11, 5))

    for (name, _), color in zip(ABLATION_VARIANTS, _COLORS):
        hist = histories.get(name)
        if hist is None or not hist["checkpoints"]:
            continue
        ax.plot(hist["checkpoints"], hist["win_rates"],
                label=name, color=color, linewidth=2.0)
        ax.plot(hist["checkpoints"], hist["draw_rates"],
                color=color, linewidth=0.8, linestyle="--", alpha=0.5)

    game_title = game_name.replace("tictactoe", "TicTacToe").replace("connect4", "Connect4")
    ax.set_title(f"{game_title} — DQN Ablation: Win Rate vs DefaultOpponent\n"
                 f"(solid = win rate, dashed = draw rate)", fontsize=11)
    ax.set_xlabel("Training Episodes")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9, loc="lower right")
    ax.yaxis.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def _plot_final_bar(
    game_name: str,
    histories: dict,
    save_path: str,
    eval_games: int,
) -> None:
    """Bar chart of final win rates with 95% Wilson CI error bars."""
    if not HAS_MPL:
        return

    from utils.evaluation import _wilson_ci

    names, win_rates, lo_errs, hi_errs = [], [], [], []
    for name, _ in ABLATION_VARIANTS:
        hist = histories.get(name)
        if hist is None:
            continue
        wr = hist.get("final_win_rate", 0.0)
        # Approximate successes from win rate and eval_games
        successes = round(wr * eval_games)
        lo, hi = _wilson_ci(successes, eval_games)
        names.append(name)
        win_rates.append(wr)
        lo_errs.append(wr - lo)
        hi_errs.append(hi - wr)

    x = np.arange(len(names))
    colors = [c for (_, _), c in zip(ABLATION_VARIANTS, _COLORS)
              if (_, _)[0] in names]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(x, win_rates, color=colors, alpha=0.85, zorder=3)
    ax.errorbar(x, win_rates,
                yerr=[lo_errs, hi_errs],
                fmt="none", color="black", capsize=5, linewidth=1.5, zorder=4)

    # Annotate bars with win rate values
    for bar, wr in zip(bars, win_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{wr:.3f}", ha="center", va="bottom", fontsize=9)

    game_title = game_name.replace("tictactoe", "TicTacToe").replace("connect4", "Connect4")
    ax.set_title(f"{game_title} — DQN Ablation: Final Win Rate vs DefaultOpponent\n"
                 f"(error bars = 95% Wilson CI)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Win Rate")
    ax.set_ylim(0, 1.15)
    ax.yaxis.grid(True, alpha=0.3, zorder=0)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---------------------------------------------------------------------------
# Per-game ablation runner
# ---------------------------------------------------------------------------

def run_ablation(
    game_name: str,
    n_episodes: int,
    eval_every: int,
    eval_games: int,
    seed: int,
    quiet: bool,
) -> dict:
    """Run all five variants for one game and return the combined results."""
    all_histories = {}
    partial_path = _abl_partial_all(game_name)

    # Load any already-completed variants
    if os.path.exists(partial_path):
        with open(partial_path) as f:
            all_histories = json.load(f)
        completed = list(all_histories.keys())
        print(f"  [resume] Already completed: {completed}")

    for i, (name, overrides) in enumerate(ABLATION_VARIANTS):
        if name in all_histories:
            print(f"\n  [{i+1}/{len(ABLATION_VARIANTS)}] Variant: {name}  -- skipped (already done)")
            continue

        print(f"\n  [{i+1}/{len(ABLATION_VARIANTS)}] Variant: {name}", flush=True)
        if overrides:
            print(f"    Overrides: {overrides}")
        else:
            print(f"    Full baseline (all improvements enabled)")

        hist = train_variant(
            variant_name=name,
            dqn_overrides=overrides,
            game_name=game_name,
            n_episodes=n_episodes,
            eval_every=eval_every,
            eval_games=eval_games,
            seed=seed,
            quiet=quiet,
        )
        all_histories[name] = hist
        print(
            f"    Done -- final win rate: {hist['final_win_rate']:.3f}  "
            f"({hist['training_time_s']:.0f}s)",
            flush=True,
        )

        # Persist after each variant so a crash doesn't lose prior work
        os.makedirs("results", exist_ok=True)
        with open(partial_path, "w") as f:
            json.dump(all_histories, f, indent=2)

    return all_histories


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def _print_summary(game_name: str, histories: dict, eval_games: int = 200) -> None:
    """Print summary table with win/draw/loss rates and z-test vs Full baseline."""
    full_hist = histories.get("Full")
    full_wr   = full_hist["win_rates"][-1] if (full_hist and full_hist["win_rates"]) else 0.0
    # Use exact win count if available (stored in eval_wins), otherwise approximate
    full_wins = (
        full_hist["eval_wins"][-1]
        if full_hist and full_hist.get("eval_wins")
        else round(full_wr * eval_games)
    )

    print(f"\n  {'-'*72}")
    print(f"  {'Variant':<22} {'Win':>7} {'Draw':>7} {'Loss':>7}  {'z (vs Full)':>12}  {'p':>7}  {'sig':>4}")
    print(f"  {'-'*72}")
    for name, _ in ABLATION_VARIANTS:
        hist = histories.get(name)
        if hist is None or not hist["win_rates"]:
            continue
        wr = hist["win_rates"][-1]
        dr = hist["draw_rates"][-1]
        lr = hist["loss_rates"][-1]

        if name == "Full":
            print(f"  {name:<22} {wr:>7.3f} {dr:>7.3f} {lr:>7.3f}  {'(baseline)':>12}")
        else:
            var_wins = (
                hist["eval_wins"][-1]
                if hist.get("eval_wins")
                else round(wr * eval_games)
            )
            z, p = _two_proportion_z_test(full_wins, eval_games, var_wins, eval_games)
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
            print(f"  {name:<22} {wr:>7.3f} {dr:>7.3f} {lr:>7.3f}  {z:>+12.2f}  {p:>7.4f}  {sig:>4}")
    print(f"  {'-'*72}")
    print(f"  (* p<0.05  ** p<0.01  *** p<0.001  ns=not significant vs Full baseline)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Empirical DQN ablation study — trains 5 variants and compares learning curves. "
                    "Re-run the same command to resume after interruption."
    )
    p.add_argument(
        "--game",
        choices=["tictactoe", "connect4", "all"],
        default="tictactoe",
        help="Game(s) to run ablation on.",
    )
    p.add_argument(
        "--episodes", type=int, default=20_000,
        help="Training episodes per variant (default 20k; enough to see ablation trends).",
    )
    p.add_argument(
        "--eval-every", type=int, default=2_500,
        help="Evaluate win rate every N episodes (default 2500).",
    )
    p.add_argument(
        "--eval-games", type=int, default=200,
        help="Games per evaluation checkpoint (default 200).",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    p.add_argument("--quiet", action="store_true", help="Suppress per-checkpoint output.")
    p.add_argument(
        "--reset", action="store_true",
        help="Ignore all existing checkpoints and start from scratch.",
    )
    args = p.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("plots",   exist_ok=True)
    os.makedirs("models",  exist_ok=True)

    games = ["tictactoe", "connect4"] if args.game == "all" else [args.game]

    if args.reset:
        print("  [--reset] Clearing all ablation checkpoints for a fresh run.")
        for game_name in games:
            paths = [_abl_partial_all(game_name)] + [
                _abl_ckpt_agent(game_name, name) for name, _ in ABLATION_VARIANTS
            ] + [
                _abl_ckpt_hist(game_name, name) for name, _ in ABLATION_VARIANTS
            ]
            for f in paths:
                if os.path.exists(f):
                    os.remove(f)
                    print(f"    Removed {f}")

    for game_name in games:
        game_title = game_name.replace("tictactoe", "TicTacToe").replace("connect4", "Connect4")
        print(f"\n{'='*60}")
        print(f"  DQN Ablation Study — {game_title}")
        print(f"  Episodes per variant : {args.episodes:,}")
        print(f"  Variants             : {len(ABLATION_VARIANTS)}")
        print(f"  Seed                 : {args.seed}")
        print("=" * 60)

        histories = run_ablation(
            game_name=game_name,
            n_episodes=args.episodes,
            eval_every=args.eval_every,
            eval_games=args.eval_games,
            seed=args.seed,
            quiet=args.quiet,
        )

        # ---- Summary table -------------------------------------------
        _print_summary(game_name, histories, eval_games=args.eval_games)

        # ---- Save JSON results ----------------------------------------
        out_path = f"results/ablation_{game_name}.json"
        with open(out_path, "w") as f:
            json.dump(histories, f, indent=2)
        print(f"\n  Results saved to {out_path}")

        # Clean up partial file now that all variants are done
        partial_path = _abl_partial_all(game_name)
        if os.path.exists(partial_path):
            os.remove(partial_path)

        # ---- Plots -------------------------------------------------------
        _plot_learning_curves(
            game_name, histories,
            save_path=f"plots/{game_name}_ablation_curves.png",
        )
        _plot_final_bar(
            game_name, histories,
            save_path=f"plots/{game_name}_ablation_bar.png",
            eval_games=args.eval_games,
        )

    print("\nAblation study complete.")


if __name__ == "__main__":
    main()
