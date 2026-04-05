"""
Interactive demo: play against any agent or watch two agents play each other.

Usage examples:
    # Play against Minimax (TicTacToe)
    python demo.py --game tictactoe --agent minimax --human-player 1

    # Watch Minimax+AB vs DefaultOpponent (Connect4)
    python demo.py --game connect4 --agent1 minimax_ab --agent2 default --watch

    # Play against trained DQN (Connect4)
    python demo.py --game connect4 --agent dqn --human-player 2

    # Play against trained Q-learning (TicTacToe)
    python demo.py --game tictactoe --agent qlearning --human-player 1

    # Watch Q-learning vs Minimax+AB (TicTacToe)
    python demo.py --game tictactoe --agent1 qlearning --agent2 minimax_ab --watch --delay 0.5
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from games.tictactoe import TicTacToe
from games.connect4 import Connect4
from agents.minimax import MinimaxAgent
from agents.qlearning import QLearningAgent
from agents.dqn import DQNAgent
from agents.default_opponent import DefaultOpponent, RandomAgent


# ------------------------------------------------------------------
# Agent factory
# ------------------------------------------------------------------

def load_agent(name: str, game_name: str):
    """Load an agent by short name for the given game."""
    name = name.lower()

    if name == "minimax":
        if game_name == "tictactoe":
            return MinimaxAgent(use_alpha_beta=False, max_depth=None)
        else:
            return MinimaxAgent(use_alpha_beta=False, max_depth=5)

    elif name in ("minimax_ab", "minimaxab", "minimax+ab"):
        if game_name == "tictactoe":
            return MinimaxAgent(use_alpha_beta=True, max_depth=None)
        else:
            return MinimaxAgent(use_alpha_beta=True, max_depth=5)

    elif name in ("default", "rule_based", "default_opponent"):
        return DefaultOpponent()

    elif name == "random":
        return RandomAgent()

    elif name in ("qlearning", "ql", "q"):
        n_actions = TicTacToe.N_ACTIONS if game_name == "tictactoe" else Connect4.N_ACTIONS
        agent = QLearningAgent(n_actions=n_actions)
        path = f"models/qlearning_{game_name}.pkl"
        if os.path.exists(path):
            agent.load(path)
            agent.epsilon = 0.0
            print(f"  Loaded Q-table from {path}  ({len(agent.q_table)} states)")
        else:
            print(f"  [WARN] No model at {path} — using untrained Q-learning (random play)")
            agent.epsilon = 1.0
        return agent

    elif name == "dqn":
        if game_name == "tictactoe":
            agent = DQNAgent(
                state_size=TicTacToe.STATE_SIZE,
                action_size=TicTacToe.N_ACTIONS,
                hidden_sizes=(128, 64),
            )
        else:
            agent = DQNAgent(
                state_size=Connect4.STATE_SIZE,
                action_size=Connect4.N_ACTIONS,
                hidden_sizes=(256, 256),
            )
        path = f"models/dqn_{game_name}.pt"
        if os.path.exists(path):
            agent.load(path)
            agent.epsilon = 0.0
            print(f"  Loaded DQN from {path}  (steps={agent.training_steps})")
        else:
            print(f"  [WARN] No model at {path} — using untrained DQN (random play)")
            agent.epsilon = 1.0
        return agent

    else:
        raise ValueError(f"Unknown agent name: '{name}'. "
                         f"Valid: minimax, minimax_ab, default, random, qlearning, dqn")


# ------------------------------------------------------------------
# Human input
# ------------------------------------------------------------------

def get_human_action(game, player: int) -> int:
    """Prompt human for a valid move."""
    valid = game.get_valid_moves()
    if isinstance(game, TicTacToe):
        prompt = f"Your move (0-8, valid: {valid}): "
    else:
        prompt = f"Your column (0-6, valid columns: {valid}): "

    while True:
        try:
            action = int(input(prompt).strip())
            if action in valid:
                return action
            print(f"  Invalid move. Valid options: {valid}")
        except (ValueError, KeyboardInterrupt):
            print()
            sys.exit(0)


# ------------------------------------------------------------------
# Human vs agent
# ------------------------------------------------------------------

def play_human_vs_agent(game_name: str, agent_name: str, human_player: int) -> None:
    GameClass = TicTacToe if game_name == "tictactoe" else Connect4
    game = GameClass()
    agent = load_agent(agent_name, game_name)
    agent_player = 3 - human_player

    sym = {1: "X", 2: "O"}
    print(f"\n  You are player {human_player} ({sym[human_player]})")
    print(f"  Agent ({agent}) is player {agent_player} ({sym[agent_player]})")
    print(f"  {'=' * 40}\n")

    game.reset()
    game.print_board()

    while not game.done:
        if game.current_player == human_player:
            action = get_human_action(game, human_player)
        else:
            print(f"  Agent thinking...", end=" ", flush=True)
            action = agent.select_action(game, agent_player)
            label = "cell" if isinstance(game, TicTacToe) else "column"
            print(f"played {label} {action}")

        game.make_move(action)
        game.print_board()

    # Result
    if game.winner == human_player:
        print("  *** You win! ***")
    elif game.winner == 0:
        print("  *** Draw! ***")
    else:
        print("  *** Agent wins! ***")


# ------------------------------------------------------------------
# Watch two agents play
# ------------------------------------------------------------------

def watch_agents(
    game_name: str,
    agent1_name: str,
    agent2_name: str,
    delay: float = 1.0,
    n_games: int = 1,
) -> None:
    GameClass = TicTacToe if game_name == "tictactoe" else Connect4
    game = GameClass()
    agent1 = load_agent(agent1_name, game_name)
    agent2 = load_agent(agent2_name, game_name)

    sym = {1: "X", 2: "O"}
    print(f"\n  Player 1 ({sym[1]}): {agent1}")
    print(f"  Player 2 ({sym[2]}): {agent2}")
    agents = {1: agent1, 2: agent2}

    wins = {1: 0, 2: 0, 0: 0}

    for g_idx in range(n_games):
        print(f"\n{'='*40}")
        print(f"  Game {g_idx+1}/{n_games}")
        print("=" * 40)
        game.reset()
        game.print_board()

        while not game.done:
            current = game.current_player
            action = agents[current].select_action(game, current)
            game.make_move(action)
            print(f"  Player {current} ({sym[current]}) -> {action}")
            game.print_board()
            if delay > 0:
                time.sleep(delay)

        wins[game.winner] += 1
        if game.winner == 0:
            print("  Draw!")
        else:
            print(f"  Player {game.winner} ({sym[game.winner]}) wins!")

    if n_games > 1:
        print(f"\n  Final: P1={wins[1]}  P2={wins[2]}  Draw={wins[0]}")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Interactive demo for TicTacToe / Connect4")
    p.add_argument(
        "--game", choices=["tictactoe", "connect4"], required=True
    )
    p.add_argument(
        "--agent",
        default=None,
        help="Agent name for human-vs-agent mode: minimax, minimax_ab, default, qlearning, dqn",
    )
    p.add_argument(
        "--agent1",
        default=None,
        help="Agent1 name for watch mode.",
    )
    p.add_argument(
        "--agent2",
        default=None,
        help="Agent2 name for watch mode.",
    )
    p.add_argument(
        "--watch",
        action="store_true",
        help="Watch two agents play instead of playing yourself.",
    )
    p.add_argument(
        "--human-player",
        type=int,
        choices=[1, 2],
        default=1,
        help="Your player number (1 or 2) in human-vs-agent mode.",
    )
    p.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds between moves in watch mode.",
    )
    p.add_argument(
        "--n-games",
        type=int,
        default=1,
        help="Number of games to watch (watch mode only).",
    )
    args = p.parse_args()

    if args.watch:
        a1 = args.agent1 or "minimax_ab"
        a2 = args.agent2 or "default"
        watch_agents(args.game, a1, a2, delay=args.delay, n_games=args.n_games)
    else:
        agent_name = args.agent or "minimax_ab"
        play_human_vs_agent(args.game, agent_name, args.human_player)


if __name__ == "__main__":
    main()
