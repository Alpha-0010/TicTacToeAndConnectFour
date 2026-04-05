"""
Training loop utilities for Q-learning and DQN agents.

Both `train_episode_*` functions implement the following MDP framing:
  - The agent always acts on its own turns.
  - After the agent acts, the opponent responds immediately.
  - The Q / DQN update uses the state AFTER the opponent's response as
    the "next state", so the agent's MDP abstracts away the opponent's turn.
  - Terminal rewards: +1 win, -1 loss, 0 draw (sparse).
  - Intermediate reward: 0 by default, or shaped (see below).

This framing is standard for two-player zero-sum board games and avoids
the need to distinguish between "agent moved last" and "opponent moved last"
terminal states during the Bellman update.

Reward Shaping (reward_shaping=True)
-------------------------------------
Potential-based reward shaping (Ng et al., 1999) adds a shaping bonus

    F(s, a, s_agent) = SHAPING_SCALE * [γ·Φ(s_agent) - Φ(s)]

where Φ(s) = game.heuristic_score(agent_player) is the board evaluation
potential, s_agent is the state immediately after the agent's move
(before the opponent responds), and γ is the discount factor from the agent.
The γ factor is required by the theoretical proof of policy invariance in
Ng et al. 1999: without it, the shaping bonus is only valid in the undiscounted
(γ=1) setting.  This decomposition provably preserves the optimal policy
and only biases value estimates, not the policy ranking.

For TicTacToe the heuristic always returns 0, so shaping has no effect.
For Connect4 the heuristic captures 2-/3-in-a-row patterns and center
control, giving the agent denser signal about intermediate move quality.

SHAPING_SCALE = 0.01 keeps the bonus well below the terminal reward
magnitude (±1.0), with typical single-move heuristic deltas of 2–10
yielding bonuses of 0.02–0.10.
"""
SHAPING_SCALE = 0.01
from typing import Dict, List, Optional

import numpy as np

from agents.qlearning import QLearningAgent
from agents.dqn import DQNAgent


# ------------------------------------------------------------------
# Reward helper
# ------------------------------------------------------------------

def _get_terminal_reward(game, agent_player: int) -> float:
    """Map terminal game outcome to a scalar reward for `agent_player`."""
    if game.winner == agent_player:
        return 1.0
    elif game.winner == 0:
        return 0.0      # draw
    else:
        return -1.0     # opponent won


# ------------------------------------------------------------------
# Q-learning training episode
# ------------------------------------------------------------------

def train_episode_qlearning(
    agent: QLearningAgent,
    opponent,
    game,
    agent_player: int = 1,
    reward_shaping: bool = False,
) -> float:
    """
    Run one self-contained Q-learning training episode.

    The agent is treated as `agent_player`; the opponent fills the other role.
    If agent_player == 2, the opponent (player 1) takes the first move.

    Args:
        reward_shaping: If True, add a potential-based intermediate reward
            proportional to the change in heuristic score caused by the
            agent's move (see module docstring for details).

    Returns:
        Total reward received by the agent in this episode.
    """
    game.reset()
    total_reward = 0.0

    # If the agent is player 2, let player 1 (opponent) move first
    if agent_player == 2 and not game.done:
        opp_action = opponent.select_action(game, game.current_player)
        game.make_move(opp_action)

    while not game.done:
        # ---- Agent's turn ------------------------------------------------
        state_key = game.get_state_key(perspective_player=agent_player)

        h_before = game.heuristic_score(agent_player) if reward_shaping else 0.0

        action = agent.select_action(game, agent_player, training=True)
        game.make_move(action)

        if game.done:
            reward = _get_terminal_reward(game, agent_player)
            next_key = game.get_state_key(perspective_player=agent_player)
            agent.update(state_key, action, reward, next_key, True, [])
            total_reward += reward
            break

        # Compute shaping bonus from agent's move (before opponent responds).
        # Formula: F(s,a,s') = SHAPING_SCALE * (γ·Φ(s') - Φ(s))
        # The γ factor matches Ng et al. 1999 exactly and is required for
        # policy invariance under discounted MDPs.
        step_reward = 0.0
        if reward_shaping:
            h_after = game.heuristic_score(agent_player)
            step_reward = SHAPING_SCALE * (agent.gamma * h_after - h_before)

        # ---- Opponent's turn ---------------------------------------------
        opp_action = opponent.select_action(game, game.current_player)
        game.make_move(opp_action)

        if game.done:
            reward = _get_terminal_reward(game, agent_player)
            next_key = game.get_state_key(perspective_player=agent_player)
            agent.update(state_key, action, reward, next_key, True, [])
            total_reward += reward
        else:
            next_key = game.get_state_key(perspective_player=agent_player)
            valid_next = game.get_valid_moves()
            agent.update(state_key, action, step_reward, next_key, False, valid_next)
            total_reward += step_reward

    agent.episodes_trained += 1
    return total_reward


# ------------------------------------------------------------------
# DQN training episode
# ------------------------------------------------------------------

def train_episode_dqn(
    agent: DQNAgent,
    opponent,
    game,
    agent_player: int = 1,
    replay_freq: int = 1,
    reward_shaping: bool = False,
) -> Optional[float]:
    """
    Run one self-contained DQN training episode.

    Transitions are stored in the replay buffer and `agent.replay()` is
    called every `replay_freq` steps. Setting replay_freq > 1 (e.g. 4)
    significantly reduces training time on larger games like Connect4
    while still providing adequate learning signal.

    Args:
        reward_shaping: If True, add a potential-based intermediate reward
            proportional to the change in heuristic score caused by the
            agent's move (see module docstring for details).

    Returns:
        Mean TD-loss over this episode, or None if the buffer was too small
        for any updates.
    """
    game.reset()
    episode_losses: List[float] = []
    step_count = 0

    if agent_player == 2 and not game.done:
        opp_action = opponent.select_action(game, game.current_player)
        game.make_move(opp_action)

    while not game.done:
        # ---- Agent's turn ------------------------------------------------
        state = game.get_state_array(agent_player)

        h_before = game.heuristic_score(agent_player) if reward_shaping else 0.0

        action = agent.select_action(game, agent_player, training=True)
        game.make_move(action)
        step_count += 1

        if game.done:
            reward = _get_terminal_reward(game, agent_player)
            next_state = game.get_state_array(agent_player)
            agent.remember(state, action, reward, next_state, True, [])
            # Always replay on terminal transitions regardless of freq
            loss = agent.replay()
            if loss is not None:
                episode_losses.append(loss)
            break

        # Compute shaping bonus from agent's move (before opponent responds).
        # Formula: F(s,a,s') = SHAPING_SCALE * (γ·Φ(s') - Φ(s))
        # The γ factor matches Ng et al. 1999 exactly and is required for
        # policy invariance under discounted MDPs.
        step_reward = 0.0
        if reward_shaping:
            h_after = game.heuristic_score(agent_player)
            step_reward = SHAPING_SCALE * (agent.gamma * h_after - h_before)

        # ---- Opponent's turn ---------------------------------------------
        opp_action = opponent.select_action(game, game.current_player)
        game.make_move(opp_action)

        if game.done:
            reward = _get_terminal_reward(game, agent_player)
            next_state = game.get_state_array(agent_player)
            agent.remember(state, action, reward, next_state, True, [])
            loss = agent.replay()
            if loss is not None:
                episode_losses.append(loss)
            break
        else:
            next_state = game.get_state_array(agent_player)
            valid_next = game.get_valid_moves()
            agent.remember(state, action, step_reward, next_state, False, valid_next)

        if step_count % replay_freq == 0:
            loss = agent.replay()
            if loss is not None:
                episode_losses.append(loss)

    agent.episodes_trained += 1
    return float(np.mean(episode_losses)) if episode_losses else None


# ------------------------------------------------------------------
# High-level training driver with progress tracking
# ------------------------------------------------------------------

def train_agent(
    agent,
    opponent,
    game,
    n_episodes: int,
    agent_player: int = 1,
    eval_every: int = 1000,
    eval_opponent=None,
    eval_game=None,
    eval_n_games: int = 200,
    verbose: bool = True,
    reward_shaping: bool = False,
) -> Dict:
    """
    Train an agent for `n_episodes` episodes and track win-rate metrics.

    Args:
        agent:          QLearningAgent or DQNAgent instance.
        opponent:       Training opponent (usually RandomAgent or DefaultOpponent).
        game:           Game instance to train on (will be reset each episode).
        n_episodes:     Total training episodes.
        agent_player:   Agent's player ID (1 or 2). Alternated every episode.
        eval_every:     Evaluate win rate every N episodes.
        eval_opponent:  Opponent to use for evaluation (defaults to opponent).
        eval_game:      Game to use for evaluation (defaults to game).
        eval_n_games:   Number of games per evaluation checkpoint.
        verbose:        Print progress to stdout.

    Returns:
        dict with keys: 'win_rates', 'draw_rates', 'loss_rates', 'checkpoints',
        'episodes', 'losses' (DQN only).
    """
    from utils.evaluation import evaluate_agents

    is_dqn = isinstance(agent, DQNAgent)
    if eval_opponent is None:
        eval_opponent = opponent
    if eval_game is None:
        eval_game = game

    history: Dict = {
        "win_rates": [],
        "draw_rates": [],
        "loss_rates": [],
        "checkpoints": [],
        "avg_losses": [],
    }

    recent_rewards: List[float] = []

    for ep in range(1, n_episodes + 1):
        # Alternate sides to reduce first-mover bias during training
        cur_player = 1 if ep % 2 == 1 else 2

        if is_dqn:
            loss = train_episode_dqn(agent, opponent, game, agent_player=cur_player,
                                     reward_shaping=reward_shaping)
            if loss is not None:
                recent_rewards.append(loss)
        else:
            reward = train_episode_qlearning(agent, opponent, game, agent_player=cur_player,
                                             reward_shaping=reward_shaping)
            recent_rewards.append(reward)

        if ep % eval_every == 0:
            # Set epsilon to 0 for clean greedy evaluation
            old_eps = agent.epsilon
            agent.epsilon = 0.0

            stats = evaluate_agents(
                game_factory=eval_game.__class__,
                agent1=agent,
                agent2=eval_opponent,
                n_games=eval_n_games,
            )
            agent.epsilon = old_eps

            wr = stats["agent1_win_rate"]
            dr = stats["draw_rate"]
            lr_ = stats["agent2_win_rate"]
            avg_loss_val = float(np.mean(recent_rewards)) if recent_rewards else 0.0

            history["win_rates"].append(wr)
            history["draw_rates"].append(dr)
            history["loss_rates"].append(lr_)
            history["checkpoints"].append(ep)
            history["avg_losses"].append(avg_loss_val)
            recent_rewards.clear()

            if verbose:
                eps_str = f"eps={agent.epsilon:.4f}"
                print(
                    f"  Ep {ep:>{len(str(n_episodes))}}/{n_episodes} | "
                    f"win={wr:.3f} draw={dr:.3f} loss={lr_:.3f} | "
                    f"{eps_str}"
                )

    return history
