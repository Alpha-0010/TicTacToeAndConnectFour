"""
Training script for Q-learning and DQN agents.

Usage examples:
    # TicTacToe Q-learning (100k episodes vs default opponent)
    python train.py --game tictactoe --agent qlearning --episodes 100000

    # TicTacToe DQN (50k episodes vs default opponent)
    python train.py --game tictactoe --agent dqn --episodes 50000

    # Connect4 Q-learning (500k episodes vs random opponent — recommended)
    python train.py --game connect4 --agent qlearning --episodes 500000 --opponent random

    # Connect4 DQN (200k episodes vs random opponent)
    python train.py --game connect4 --agent dqn --episodes 200000 --opponent random

    # Self-play DQN (agent trains against lagged copy of itself)
    python train.py --game connect4 --agent dqn --episodes 200000 --opponent selfplay

    # Curriculum: start vs random, auto-switch to default when win-rate >= 0.5
    python train.py --game tictactoe --agent dqn --episodes 50000 --curriculum

All trained models are saved to the models/ directory.
Training metrics (win rates over time) are saved to results/.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from games.tictactoe import TicTacToe
from games.connect4 import Connect4
from agents.qlearning import QLearningAgent
from agents.dqn import DQNAgent
from agents.default_opponent import DefaultOpponent, RandomAgent
from agents.selfplay import SelfPlayOpponent
from utils.training import train_episode_qlearning, train_episode_dqn
from utils.evaluation import evaluate_agents


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train Q-learning or DQN agents on TicTacToe / Connect4"
    )
    p.add_argument(
        "--game",
        choices=["tictactoe", "connect4"],
        required=True,
        help="Game to train on.",
    )
    p.add_argument(
        "--agent",
        choices=["qlearning", "dqn"],
        required=True,
        help="RL algorithm to train.",
    )
    p.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of training episodes (default: 100k TTT, 500k C4 for Q; 50k TTT, 200k C4 for DQN).",
    )
    p.add_argument(
        "--opponent",
        choices=["random", "default", "selfplay"],
        default=None,
        help="Training opponent (default: 'default' for TTT, 'random' for C4).",
    )
    p.add_argument("--alpha", type=float, default=0.1, help="Q-learning rate (Q-learning only).")
    p.add_argument("--gamma", type=float, default=0.99, help="Discount factor.")
    p.add_argument("--epsilon", type=float, default=1.0, help="Initial epsilon.")
    p.add_argument("--epsilon-min", type=float, default=0.05, help="Minimum epsilon.")
    p.add_argument("--epsilon-decay", type=float, default=None, help="Epsilon decay per step.")
    p.add_argument("--lr", type=float, default=1e-3, help="DQN learning rate.")
    p.add_argument("--batch-size", type=int, default=64, help="DQN batch size.")
    p.add_argument(
        "--hidden-sizes",
        type=int,
        nargs="+",
        default=None,
        help="DQN hidden layer sizes (e.g. --hidden-sizes 256 256).",
    )
    p.add_argument("--target-update", type=int, default=None, help="DQN target network update freq.")
    p.add_argument("--eval-every", type=int, default=5000, help="Evaluate every N episodes.")
    p.add_argument("--eval-games", type=int, default=200, help="Games per evaluation checkpoint.")
    p.add_argument("--save-path", type=str, default=None, help="Override default model save path.")
    p.add_argument("--load-path", type=str, default=None, help="Continue training from checkpoint.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--quiet", action="store_true", help="Suppress per-checkpoint output.")
    # Self-play
    p.add_argument(
        "--selfplay-update", type=int, default=1000,
        help="Self-play: refresh frozen opponent every N select_action calls (default 1000).",
    )
    # Curriculum learning
    p.add_argument(
        "--curriculum", action="store_true",
        help="Start training vs RandomAgent, switch to the main opponent automatically.",
    )
    p.add_argument(
        "--curriculum-switch", type=int, default=0,
        help="Curriculum: switch opponent at this episode (0 = use win-rate threshold).",
    )
    p.add_argument(
        "--curriculum-threshold", type=float, default=0.5,
        help="Curriculum: switch when win rate vs random exceeds this value (default 0.5).",
    )
    # Reward shaping
    p.add_argument(
        "--reward-shaping", action="store_true", dest="reward_shaping",
        help=(
            "Enable potential-based reward shaping: adds SHAPING_SCALE * "
            "d_heuristic as an intermediate reward after every agent move. "
            "Provably policy-invariant (Ng et al. 1999). Recommended for "
            "Connect4 DQN to densify the reward signal."
        ),
    )
    # CNN architecture
    p.add_argument(
        "--cnn", action="store_true",
        help="Use convolutional DQN (CnnDuelingQNetwork) instead of MLP.",
    )
    p.add_argument("--cnn-filters", type=int, default=64,
                   help="Number of filters per CNN layer (default 64).")
    p.add_argument("--cnn-hidden", type=int, default=256,
                   help="Hidden size of the CNN FC heads (default 256).")
    p.add_argument(
        "--n-step", type=int, default=3,
        help=(
            "N-step return horizon for DQN (default 3). "
            "Computes G_t^{(n)} = sum_{k=0}^{n-1} gamma^k * r_{t+k} "
            "and bootstraps from s_{t+n} with gamma^n. "
            "n=1 recovers standard 1-step DQN."
        ),
    )
    return p


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    args = build_parser().parse_args()

    # Reproducibility
    np.random.seed(args.seed)
    import random; random.seed(args.seed)
    try:
        import torch; torch.manual_seed(args.seed)
    except ImportError:
        pass

    # ---- Game setup --------------------------------------------------
    if args.game == "tictactoe":
        GameClass = TicTacToe
        n_actions = TicTacToe.N_ACTIONS
        state_size = TicTacToe.STATE_SIZE
        default_episodes = 50000 if args.agent == "dqn" else 100000
        default_opponent_type = "default"
        default_hidden = (128, 64)
        default_target_update = 500
        default_epsilon_decay = 0.9995
    else:
        GameClass = Connect4
        n_actions = Connect4.N_ACTIONS
        state_size = Connect4.STATE_SIZE
        default_episodes = 200000 if args.agent == "dqn" else 500000
        # Assignment recommendation: use random opponent for Connect4 RL training
        default_opponent_type = "random"
        default_hidden = (256, 256)
        default_target_update = 1000
        default_epsilon_decay = 0.9999

    n_episodes = args.episodes or default_episodes
    opponent_type = args.opponent or default_opponent_type
    epsilon_decay = args.epsilon_decay if args.epsilon_decay is not None else default_epsilon_decay
    hidden_sizes = tuple(args.hidden_sizes) if args.hidden_sizes else default_hidden
    target_update = args.target_update if args.target_update is not None else default_target_update

    # ---- Opponent (self-play is deferred until after agent creation) -----
    eval_opponent = DefaultOpponent()   # always evaluate against the stronger opponent
    if opponent_type == "random":
        base_opponent = RandomAgent()
    elif opponent_type == "selfplay":
        base_opponent = None            # created after agent below
    else:
        base_opponent = DefaultOpponent()

    print(f"\n{'='*60}")
    print(f"  Game:           {args.game.upper()}")
    agent_label = args.agent.upper()
    if args.agent == "dqn" and args.cnn:
        agent_label += " (CNN)"
    print(f"  Agent:          {agent_label}")
    print(f"  Train opponent: {opponent_type}")
    print(f"  Eval opponent:  {eval_opponent}")
    print(f"  Episodes:       {n_episodes:,}")
    if args.curriculum:
        switch_ep = args.curriculum_switch or 0
        switch_str = (f"ep {switch_ep}" if switch_ep
                      else f"win-rate >= {args.curriculum_threshold}")
        print(f"  Curriculum:     Random -> {opponent_type} at {switch_str}")
    print(f"{'='*60}\n")

    # ---- Agent creation ----------------------------------------------
    if args.agent == "qlearning":
        agent = QLearningAgent(
            n_actions=n_actions,
            alpha=args.alpha,
            gamma=args.gamma,
            epsilon=args.epsilon,
            epsilon_min=args.epsilon_min,
            epsilon_decay=epsilon_decay,
        )
        save_path = args.save_path or f"models/qlearning_{args.game}.pkl"

    else:  # dqn
        if args.game == "tictactoe":
            board_shape = (3, 3)
        else:
            board_shape = (6, 7)
        agent = DQNAgent(
            state_size=state_size,
            action_size=n_actions,
            hidden_sizes=hidden_sizes,
            lr=args.lr,
            gamma=args.gamma,
            epsilon=args.epsilon,
            epsilon_min=args.epsilon_min,
            epsilon_decay=epsilon_decay,
            batch_size=args.batch_size,
            target_update_freq=target_update,
            use_cnn=args.cnn,
            board_shape=board_shape if args.cnn else None,
            cnn_filters=args.cnn_filters,
            cnn_hidden=args.cnn_hidden,
            n_step=args.n_step,
        )
        save_path = args.save_path or f"models/dqn_{args.game}.pt"

    # Resume from checkpoint
    if args.load_path and os.path.exists(args.load_path):
        agent.load(args.load_path)
        print(f"Resumed from {args.load_path} (ep={agent.episodes_trained})\n")

    # Finalise self-play opponent (needs agent to exist first)
    if opponent_type == "selfplay":
        base_opponent = SelfPlayOpponent(agent, update_every=args.selfplay_update)
        print(f"  Self-play opponent: {base_opponent}\n")

    opponent = base_opponent

    # ---- Training loop -----------------------------------------------
    game = GameClass()
    eval_game_class = GameClass
    history = {
        "win_rates": [], "draw_rates": [], "loss_rates": [],
        "checkpoints": [], "avg_losses": [],
    }

    start_time = time.time()
    # Connect4 DQN: replay every 4 steps to reduce per-step overhead (4x speedup)
    dqn_replay_freq = 4 if (args.game == "connect4" and args.agent == "dqn") else 1

    recent_losses: list = []

    # Episode range: start after already-trained episodes so --episodes means
    # total target, not additional.  If episodes_trained >= n_episodes the
    # loop body never executes (training already complete).
    start_ep = agent.episodes_trained + 1 if hasattr(agent, "episodes_trained") else 1

    # Curriculum setup — handle resume correctly by checking how far we already got
    curriculum_switched = False
    if args.curriculum:
        curriculum_switch_ep = args.curriculum_switch  # 0 means "use threshold"
        # If resuming past the switch point, jump straight to phase 2
        if curriculum_switch_ep > 0 and start_ep > curriculum_switch_ep:
            curriculum_switched = True
            train_opponent = opponent
            if not args.quiet:
                print(f"  Curriculum: already in phase 2 (resumed at ep {start_ep - 1})\n")
        else:
            train_opponent = RandomAgent()   # phase 1: easy opponent
            if curriculum_switch_ep > 0 and not args.quiet:
                print(f"  Curriculum phase 1: RandomAgent for {curriculum_switch_ep} episodes\n")
    else:
        train_opponent = opponent

    for ep in range(start_ep, n_episodes + 1):
        # ---- Curriculum episode-based switch -------------------------
        if (args.curriculum and not curriculum_switched
                and curriculum_switch_ep > 0 and ep >= curriculum_switch_ep):
            train_opponent = opponent
            curriculum_switched = True
            if not args.quiet:
                print(f"\n  [Curriculum] Ep {ep}: switched to {opponent}\n")

        cur_player = 1 if ep % 2 == 1 else 2

        if args.agent == "qlearning":
            reward = train_episode_qlearning(agent, train_opponent, game, agent_player=cur_player,
                                             reward_shaping=args.reward_shaping)
            recent_losses.append(reward)
        else:
            loss = train_episode_dqn(agent, train_opponent, game, agent_player=cur_player,
                                     replay_freq=dqn_replay_freq,
                                     reward_shaping=args.reward_shaping)
            if loss is not None:
                recent_losses.append(loss)

        # Periodic evaluation
        if ep % args.eval_every == 0:
            old_eps = agent.epsilon
            agent.epsilon = 0.0   # fully greedy for clean evaluation

            stats = evaluate_agents(
                game_factory=eval_game_class,
                agent1=agent,
                agent2=eval_opponent,
                n_games=args.eval_games,
            )
            agent.epsilon = old_eps

            wr = stats["agent1_win_rate"]
            dr = stats["draw_rate"]
            lr_ = stats["agent2_win_rate"]
            avg_loss = float(np.mean(recent_losses)) if recent_losses else 0.0
            recent_losses.clear()

            history["win_rates"].append(wr)
            history["draw_rates"].append(dr)
            history["loss_rates"].append(lr_)
            history["checkpoints"].append(ep)
            history["avg_losses"].append(avg_loss)

            # ---- Curriculum win-rate-based switch --------------------
            if (args.curriculum and not curriculum_switched
                    and curriculum_switch_ep == 0
                    and wr >= args.curriculum_threshold):
                train_opponent = opponent
                curriculum_switched = True
                if not args.quiet:
                    print(
                        f"\n  [Curriculum] Ep {ep}: win rate {wr:.3f} >= "
                        f"{args.curriculum_threshold:.2f} — switched to {opponent}\n"
                    )

            # Save checkpoint so training can be resumed if interrupted
            os.makedirs("models", exist_ok=True)
            agent.save(save_path)

            if not args.quiet:
                elapsed = time.time() - start_time
                phase = "" if not args.curriculum else (
                    " [phase1-random]" if not curriculum_switched else " [phase2-main]"
                )
                print(
                    f"  [{ep:>{len(str(n_episodes))}}/{n_episodes}] "
                    f"win={wr:.3f} draw={dr:.3f} loss={lr_:.3f} | "
                    f"eps={agent.epsilon:.4f} | {elapsed:.0f}s{phase}"
                    f"  [ckpt saved]"
                )

    # ---- Save model and history --------------------------------------
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    agent.save(save_path)
    print(f"\nModel saved to: {save_path}")

    history_path = save_path.replace(".pkl", "_history.json").replace(".pt", "_history.json")
    history_path = os.path.join("results", os.path.basename(history_path))
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to: {history_path}")

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.1f}s  ({total_time/60:.1f} min)")

    if history["win_rates"]:
        final_wr = history["win_rates"][-1]
        print(f"Final win rate vs DefaultOpponent: {final_wr:.3f}")

    # Print Q-learning state-space coverage so the user can see convergence status
    if args.agent == "qlearning" and hasattr(agent, "state_space_coverage"):
        print(f"\n{agent.state_space_coverage()}")


if __name__ == "__main__":
    main()
