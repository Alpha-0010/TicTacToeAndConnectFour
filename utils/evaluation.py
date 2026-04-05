"""
Head-to-head evaluation utilities.
"""
import math
from typing import Callable, Dict, Optional, Tuple, Type

import numpy as np


# ------------------------------------------------------------------
# Statistical helpers
# ------------------------------------------------------------------

def _norm_cdf(z: float) -> float:
    """Standard normal CDF via math.erfc — no scipy dependency."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _wilson_ci(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """
    Wilson score 95% confidence interval for a proportion.
    """
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z / denom) * np.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return (max(0.0, center - margin), min(1.0, center + margin))


def _two_proportion_z_test(k1: int, n1: int, k2: int, n2: int) -> Tuple[float, float]:
    """
    Two-proportion z-test for H0: p1 == p2 (two-tailed).
    """
    if n1 == 0 or n2 == 0:
        return (0.0, 1.0)
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se < 1e-12:
        return (0.0, 1.0) if abs(p1 - p2) < 1e-12 else (float("inf"), 0.0)
    z = (p1 - p2) / se
    p_val = 2.0 * (1.0 - _norm_cdf(abs(z)))
    return (float(z), float(p_val))


def compute_elo(
    round_robin_results: Dict,
    k: float = 32.0,
    initial: float = 1500.0,
    n_iter: int = 100,
) -> Dict[str, float]:
    """
    Compute Elo ratings from round-robin pairwise results.
    """
    names: set = set()
    for n1, n2 in round_robin_results:
        names.add(n1)
        names.add(n2)

    ratings: Dict[str, float] = {n: initial for n in names}

    for _ in range(n_iter):
        for (n1, n2), stats in round_robin_results.items():
            r1, r2 = ratings[n1], ratings[n2]
            # Expected scores under current ratings
            e1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
            e2 = 1.0 - e1
            # Actual fractional scores
            s1 = stats["agent1_win_rate"] + 0.5 * stats["draw_rate"]
            s2 = stats["agent2_win_rate"] + 0.5 * stats["draw_rate"]
            ratings[n1] += k * (s1 - e1)
            ratings[n2] += k * (s2 - e2)

    return dict(sorted(ratings.items(), key=lambda x: -x[1]))


# ------------------------------------------------------------------
# Single game
# ------------------------------------------------------------------

def play_game(
    game,
    agent1,
    agent2,
    agent1_player: int = 1,
    verbose: bool = False,
) -> Dict:
    """
    Play one complete game.

    Args:
        game:          Fresh or reset game instance.
        agent1:        Agent playing as `agent1_player`.
        agent2:        Agent playing as the other player.
        agent1_player: Player ID for agent1 (1 or 2).
        verbose:       Print board after every move.

    Returns:
        Dict with keys: winner, moves, draw, agent1_win, agent2_win.
    """
    game.reset()
    agent2_player = 3 - agent1_player
    agents = {agent1_player: agent1, agent2_player: agent2}
    moves = 0

    while not game.done:
        current = game.current_player
        action = agents[current].select_action(game, current)
        game.make_move(action)
        moves += 1
        if verbose:
            game.print_board()

    return {
        "winner": game.winner,
        "moves": moves,
        "draw": game.winner == 0,
        "agent1_win": game.winner == agent1_player,
        "agent2_win": game.winner == agent2_player,
    }


# ------------------------------------------------------------------
# Multi-game evaluation
# ------------------------------------------------------------------

def evaluate_agents(
    game_factory: Type,
    agent1,
    agent2,
    n_games: int = 200,
    agent1_name: str = "Agent1",
    agent2_name: str = "Agent2",
    verbose: bool = False,
) -> Dict:
    """
    Evaluate two agents over `n_games`, alternating first-mover to remove bias.
    """
    agent1_wins = 0
    agent2_wins = 0
    draws = 0
    game_lengths = []

    for i in range(n_games):
        game = game_factory()
        # Even games: agent1 is player 1 (moves first)
        # Odd games:  agent1 is player 2 (moves second)
        agent1_player = 1 if i % 2 == 0 else 2

        result = play_game(game, agent1, agent2, agent1_player=agent1_player, verbose=verbose)
        game_lengths.append(result["moves"])

        if result["agent1_win"]:
            agent1_wins += 1
        elif result["agent2_win"]:
            agent2_wins += 1
        else:
            draws += 1

    total = n_games
    return {
        "agent1_name": agent1_name,
        "agent2_name": agent2_name,
        "agent1_wins": agent1_wins,
        "agent2_wins": agent2_wins,
        "draws": draws,
        "total_games": total,
        "agent1_win_rate": agent1_wins / total,
        "agent2_win_rate": agent2_wins / total,
        "draw_rate": draws / total,
        # 95% Wilson score confidence intervals for each rate
        "agent1_win_ci95": _wilson_ci(agent1_wins, total),
        "agent2_win_ci95": _wilson_ci(agent2_wins, total),
        "draw_ci95": _wilson_ci(draws, total),
        "avg_game_length": float(np.mean(game_lengths)),
        "std_game_length": float(np.std(game_lengths)),
        "game_lengths": game_lengths,
    }


# ------------------------------------------------------------------
# Round-robin tournament
# ------------------------------------------------------------------

def round_robin(
    game_factory: Type,
    agents: Dict[str, object],
    n_games: int = 100,
    verbose: bool = False,
) -> Dict:
    """
    Run a full round-robin tournament between all agent pairs.
    """
    names = list(agents.keys())
    results = {}

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n1, n2 = names[i], names[j]
            if verbose:
                print(f"  {n1} vs {n2}...")
            stats = evaluate_agents(
                game_factory=game_factory,
                agent1=agents[n1],
                agent2=agents[n2],
                n_games=n_games,
                agent1_name=n1,
                agent2_name=n2,
            )
            # Annotate with two-proportion z-test: H0 win rates are equal
            z, p = _two_proportion_z_test(
                stats["agent1_wins"], stats["total_games"],
                stats["agent2_wins"], stats["total_games"],
            )
            stats["win_rate_z"] = z
            stats["win_rate_p"] = p
            results[(n1, n2)] = stats

    return results
