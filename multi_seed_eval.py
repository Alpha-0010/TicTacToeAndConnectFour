"""
Multi-seed evaluation for DQN on TicTacToe and Connect4.

Trains DQN with N_SEEDS different random seeds and reports mean ± std
win rate across seeds, providing statistically robust conclusions.

This addresses the single-seed limitation of the main evaluation — with
multiple seeds, results are not confounded by lucky/unlucky weight
initialisation or experience sampling.

Results are saved to results/multi_seed_<game>.json.
Plots are saved to plots/<game>_multi_seed.png.

Checkpointing / Resume
-----------------------
Each seed's model and history is checkpointed after every eval interval.
Re-run the same command to resume after interruption.

Usage
-----
    # TicTacToe (3 seeds, ~15 min on GPU)
    python multi_seed_eval.py --game tictactoe --seeds 3

    # Connect4 (3 seeds, ~1.5 hours on GPU)
    python multi_seed_eval.py --game connect4 --seeds 3

    # Both games
    python multi_seed_eval.py --game all --seeds 3

    # Resume after interruption:
    python multi_seed_eval.py --game tictactoe --seeds 3

    # Start fresh:
    python multi_seed_eval.py --game tictactoe --seeds 3 --reset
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
from utils.evaluation import evaluate_agents, _wilson_ci

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# Fixed seeds for reproducibility
SEED_LIST = [42, 123, 777, 2024, 31415]

# ---- Checkpoint helpers ------------------------------------------------

def _ckpt_agent_path(game_name: str, seed: int) -> str:
    return f"models/multiseed_ckpt_{game_name}_s{seed}.pt"

def _ckpt_hist_path(game_name: str, seed: int) -> str:
    return f"results/multiseed_partial_{game_name}_s{seed}.json"

def _partial_all_path(game_name: str) -> str:
    return f"results/multiseed_partial_{game_name}.json"


# ---- Training ----------------------------------------------------------

def train_one_seed(
    seed: int,
    game_name: str,
    n_episodes: int,
    curriculum_switch: int,
    eval_every: int,
    eval_games: int,
    quiet: bool,
) -> dict:
    """Train one seed with checkpoint/resume support."""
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
        use_cnn      = False
    else:
        GameClass    = Connect4
        state_size   = Connect4.STATE_SIZE
        action_size  = Connect4.N_ACTIONS
        hidden_sizes = (256, 256)
        target_upd   = 1000
        eps_decay    = 0.9999
        use_cnn      = True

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
        use_cnn=use_cnn,
        board_shape=(6, 7) if use_cnn else None,
        n_step=1,
    )

    ckpt_agent = _ckpt_agent_path(game_name, seed)
    ckpt_hist  = _ckpt_hist_path(game_name, seed)

    history = {
        "seed": seed,
        "eval_games": eval_games,
        "checkpoints": [],
        "win_rates": [],
        "draw_rates": [],
        "loss_rates": [],
        "eval_wins": [],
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
            if start_ep > curriculum_switch:
                curriculum_switched = True
            print(
                f"      [resume] seed={seed}: loaded ep {history['checkpoints'][-1]} "
                f"(win={history['win_rates'][-1]:.3f})"
            )
    elif os.path.exists(ckpt_hist) or os.path.exists(ckpt_agent):
        print(f"      [warn] Incomplete checkpoint for seed={seed}, starting fresh.")

    if start_ep > n_episodes:
        history.setdefault("final_win_rate", history["win_rates"][-1] if history["win_rates"] else 0.0)
        history.setdefault("final_wins",     history["eval_wins"][-1]  if history["eval_wins"]  else 0)
        history.setdefault("training_time_s", 0.0)
        return history

    game     = GameClass()
    eval_opp = DefaultOpponent()

    if game_name == "connect4":
        train_opp = RandomAgent() if not curriculum_switched else DefaultOpponent()
    else:
        train_opp = DefaultOpponent()

    start_time = time.time()

    for ep in range(start_ep, n_episodes + 1):
        # Curriculum switch for Connect4
        if game_name == "connect4" and not curriculum_switched and ep > curriculum_switch:
            curriculum_switched = True
            train_opp = DefaultOpponent()

        cur_player = 1 if ep % 2 == 1 else 2
        train_episode_dqn(
            agent, train_opp, game,
            agent_player=cur_player,
            replay_freq=4,
        )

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

            os.makedirs("models", exist_ok=True)
            os.makedirs("results", exist_ok=True)
            agent.save(ckpt_agent)
            with open(ckpt_hist, "w") as f:
                json.dump(history, f, indent=2)

            if not quiet:
                elapsed = time.time() - start_time
                print(
                    f"      seed={seed}  [{ep:>{len(str(n_episodes))}}/{n_episodes}] "
                    f"win={stats['agent1_win_rate']:.3f}  eps={agent.epsilon:.4f}  "
                    f"{elapsed:.0f}s  [ckpt saved]",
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


# ---- Plot --------------------------------------------------------------

def _plot_multi_seed(game_name, all_seed_histories, save_path):
    if not HAS_MPL or not all_seed_histories:
        return

    # Align checkpoints (use first seed's checkpoints as reference)
    ref_ckpts = all_seed_histories[0]["checkpoints"]
    win_matrix = []
    for h in all_seed_histories:
        if h["checkpoints"] == ref_ckpts:
            win_matrix.append(h["win_rates"])

    if not win_matrix:
        return

    win_matrix = np.array(win_matrix)   # (n_seeds, n_checkpoints)
    mean_wr = win_matrix.mean(axis=0)
    std_wr  = win_matrix.std(axis=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(ref_ckpts, mean_wr, color="#2ecc71", linewidth=2.5, label="Mean win rate")
    ax.fill_between(ref_ckpts,
                    mean_wr - std_wr, mean_wr + std_wr,
                    color="#2ecc71", alpha=0.25, label="+/- 1 std dev")
    for i, h in enumerate(all_seed_histories):
        ax.plot(h["checkpoints"], h["win_rates"],
                color="#95a5a6", linewidth=0.8, alpha=0.5,
                label=f"seed={h['seed']}" if i == 0 else f"seed={h['seed']}")

    game_title = game_name.replace("tictactoe", "TicTacToe").replace("connect4", "Connect4")
    ax.set_title(
        f"{game_title} DQN -- Multi-seed Win Rate vs DefaultOpponent\n"
        f"({len(all_seed_histories)} seeds: mean ± 1 std dev shown)",
        fontsize=10,
    )
    ax.set_xlabel("Training Episodes")
    ax.set_ylabel("Win Rate")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=2)
    ax.yaxis.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ---- Summary -----------------------------------------------------------

def _print_summary(game_name, all_seed_histories, eval_games):
    if not all_seed_histories:
        return

    final_wrs = [h["final_win_rate"] for h in all_seed_histories]
    seeds     = [h["seed"] for h in all_seed_histories]
    mean_wr   = float(np.mean(final_wrs))
    std_wr    = float(np.std(final_wrs))
    min_wr    = float(np.min(final_wrs))
    max_wr    = float(np.max(final_wrs))

    game_title = game_name.replace("tictactoe", "TicTacToe").replace("connect4", "Connect4")
    print(f"\n  {'='*60}")
    print(f"  {game_title} DQN -- Multi-seed Summary ({len(seeds)} seeds)")
    print(f"  {'='*60}")
    print(f"  Seeds tested   : {seeds}")
    print(f"  Final win rates: {[f'{w:.3f}' for w in final_wrs]}")
    print(f"  Mean ± Std     : {mean_wr:.3f} ± {std_wr:.3f}")
    print(f"  Range          : [{min_wr:.3f}, {max_wr:.3f}]")
    print(f"  {'='*60}")
    print(f"\n  Per-seed results:")
    print(f"  {'Seed':<8} {'Final Win Rate':>16} {'95% Wilson CI':>20}")
    print(f"  {'-'*46}")
    for h in all_seed_histories:
        wr   = h["final_win_rate"]
        n_ev = h.get("eval_games", eval_games)
        wins = h.get("final_wins", round(wr * n_ev))
        lo, hi = _wilson_ci(wins, n_ev)
        print(f"  {h['seed']:<8} {wr:>16.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"  {'-'*46}")
    print(f"  Mean           : {mean_wr:>16.3f}  (std={std_wr:.3f})")


# ---- Per-game runner ---------------------------------------------------

def run_game(game_name, n_seeds, n_episodes, curriculum_switch, eval_every, eval_games,
             seed_list, quiet):
    all_histories = []
    partial_path = _partial_all_path(game_name)

    completed_seeds = {}
    if os.path.exists(partial_path):
        with open(partial_path) as f:
            completed_seeds = json.load(f)
        print(f"  [resume] Already completed seeds: {list(completed_seeds.keys())}")

    seeds_to_run = seed_list[:n_seeds]

    for i, seed in enumerate(seeds_to_run):
        seed_key = str(seed)
        if seed_key in completed_seeds:
            print(f"\n  [Seed {i+1}/{n_seeds}] seed={seed}  -- skipped (already done)")
            all_histories.append(completed_seeds[seed_key])
            continue

        print(f"\n  [Seed {i+1}/{n_seeds}] seed={seed}", flush=True)
        h = train_one_seed(
            seed=seed,
            game_name=game_name,
            n_episodes=n_episodes,
            curriculum_switch=curriculum_switch,
            eval_every=eval_every,
            eval_games=eval_games,
            quiet=quiet,
        )
        all_histories.append(h)
        completed_seeds[seed_key] = h

        print(
            f"    Done -- final win rate: {h['final_win_rate']:.3f}  ({h['training_time_s']:.0f}s)",
            flush=True,
        )

        os.makedirs("results", exist_ok=True)
        with open(partial_path, "w") as f:
            json.dump(completed_seeds, f, indent=2)

    return all_histories


# ---- Main --------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Multi-seed DQN evaluation. Re-run same command to resume."
    )
    p.add_argument("--game",   choices=["tictactoe", "connect4", "all"], default="tictactoe")
    p.add_argument("--seeds",  type=int, default=3, help="Number of seeds to run (max 5).")
    p.add_argument("--episodes",          type=int, default=None,
                   help="Episodes per seed (default: 50000 TTT, 50000 C4).")
    p.add_argument("--curriculum-switch", type=int, default=None,
                   help="Curriculum switch episode (default: 10000 TTT, 25000 C4).")
    p.add_argument("--eval-every",        type=int, default=5_000)
    p.add_argument("--eval-games",        type=int, default=200)
    p.add_argument("--quiet",             action="store_true")
    p.add_argument("--reset",             action="store_true",
                   help="Clear all checkpoints and start fresh.")
    args = p.parse_args()

    n_seeds = min(args.seeds, len(SEED_LIST))
    os.makedirs("results", exist_ok=True)
    os.makedirs("plots",   exist_ok=True)
    os.makedirs("models",  exist_ok=True)

    games = ["tictactoe", "connect4"] if args.game == "all" else [args.game]

    if args.reset:
        print("  [--reset] Clearing multi-seed checkpoints.")
        for gn in games:
            for seed in SEED_LIST[:n_seeds]:
                for path in [_ckpt_agent_path(gn, seed), _ckpt_hist_path(gn, seed)]:
                    if os.path.exists(path):
                        os.remove(path)
                        print(f"    Removed {path}")
            if os.path.exists(_partial_all_path(gn)):
                os.remove(_partial_all_path(gn))
                print(f"    Removed {_partial_all_path(gn)}")

    for game_name in games:
        game_title = game_name.replace("tictactoe", "TicTacToe").replace("connect4", "Connect4")

        # Game-specific defaults
        n_episodes = args.episodes or (50_000 if game_name == "tictactoe" else 50_000)
        curriculum_switch = args.curriculum_switch or (10_000 if game_name == "tictactoe" else 25_000)

        print(f"\n{'='*60}")
        print(f"  Multi-seed DQN Evaluation -- {game_title}")
        print(f"  Seeds            : {SEED_LIST[:n_seeds]}")
        print(f"  Episodes/seed    : {n_episodes:,}")
        print(f"  Curriculum switch: ep {curriculum_switch:,}")
        print("=" * 60)

        all_seed_histories = run_game(
            game_name=game_name,
            n_seeds=n_seeds,
            n_episodes=n_episodes,
            curriculum_switch=curriculum_switch,
            eval_every=args.eval_every,
            eval_games=args.eval_games,
            seed_list=SEED_LIST,
            quiet=args.quiet,
        )

        _print_summary(game_name, all_seed_histories, args.eval_games)

        final_path = f"results/multi_seed_{game_name}.json"
        with open(final_path, "w") as f:
            json.dump(
                {str(h["seed"]): h for h in all_seed_histories},
                f, indent=2,
            )
        print(f"\n  Results saved to {final_path}")

        partial_path = _partial_all_path(game_name)
        if os.path.exists(partial_path):
            os.remove(partial_path)

        _plot_multi_seed(game_name, all_seed_histories,
                         f"plots/{game_name}_multi_seed.png")

    print("\nMulti-seed evaluation complete.")


if __name__ == "__main__":
    main()
