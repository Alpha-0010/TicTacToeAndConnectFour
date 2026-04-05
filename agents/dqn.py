"""
Deep Q-Network (DQN) agent with seven improvements over the vanilla baseline.

Improvements (all enabled by default):
  Double DQN        — policy net selects the action, target net evaluates it;
                      reduces Q-value overestimation bias (van Hasselt et al. 2016).
  Dueling network   — separate value V(s) and advantage A(s,a) streams;
                      Q(s,a) = V(s) + A(s,a) − mean_a'[A(s,a')].
  Huber loss        — smooth-L1 (SmoothL1Loss) is robust to large TD-error
                      outliers that distort MSE gradients.
  Soft target update — Polyak averaging every gradient step (τ≈0.005) instead
                       of hard copies every N steps; smoother training curves.
  Vectorised masking — illegal-action masking via tensor indexing; no inner
                       Python loop over each sample in the batch.
  Prioritised Replay — transitions sampled ∝ |TD-error|^α with IS-weight
                       correction; focuses learning on informative transitions.
  N-step returns     — multi-step TD target reduces variance and propagates
                       rewards faster through the value function (Sutton 1988).
                       Target: G_t^{(n)} + γ^n · Q(s_{t+n}) · (1 − done)
                       where G_t^{(n)} = Σ_{k=0}^{n-1} γ^k · r_{t+k}.
                       n=1 recovers standard 1-step DQN (default preserved).
"""
import os
import random
from collections import deque
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ===========================================================================
# Neural network architectures
# ===========================================================================

class DQNetwork(nn.Module):
    """Standard fully-connected Q-network (kept for loading legacy checkpoints)."""

    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_sizes: Tuple[int, ...] = (256, 256),
    ):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = state_size
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, action_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DuelingDQNetwork(nn.Module):
    """
    Dueling Q-network architecture (MLP backbone).

    A shared backbone feeds two independent heads:
      • Value stream      V(s)    → scalar
      • Advantage stream  A(s,a)  → one value per action

    Combination: Q(s,a) = V(s) + A(s,a) − mean_{a'}[A(s,a')]

    This lets the network learn how good a state is independently of
    individual action advantages, improving stability especially in states
    where the choice of action doesn't matter much.
    """

    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_sizes: Tuple[int, ...] = (256, 256),
    ):
        super().__init__()
        # Shared backbone — all but the last hidden dimension
        backbone_sizes = hidden_sizes[:-1] if len(hidden_sizes) > 1 else ()
        stream_size = hidden_sizes[-1]

        shared_layers: List[nn.Module] = []
        in_dim = state_size
        for h in backbone_sizes:
            shared_layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        self.shared = nn.Sequential(*shared_layers) if shared_layers else nn.Identity()

        # Value stream: V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(in_dim, stream_size), nn.ReLU(),
            nn.Linear(stream_size, 1),
        )
        # Advantage stream: A(s, a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(in_dim, stream_size), nn.ReLU(),
            nn.Linear(stream_size, action_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.shared(x)
        value     = self.value_stream(features)           # (B, 1)
        advantage = self.advantage_stream(features)       # (B, A)
        # Subtract mean advantage for identifiability
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class CnnDuelingQNetwork(nn.Module):
    """
    Convolutional Dueling Q-network for grid-based board games.

    Treats the flat state vector as a 2-D board and builds three binary
    input channels:
      • channel 0 — own pieces   (cells where state == +1)
      • channel 1 — opponent     (cells where state == -1)
      • channel 2 — empty cells  (cells where state ==  0)

    Three conv layers (kernel 3×3, same-padding) preserve the spatial
    dimensions, then two independent FC heads produce V(s) and A(s,a)
    for the Dueling combination Q = V + A − mean(A).

    Spatial feature extraction lets the network learn patterns such as
    "three in a row" or "blocking a diagonal" directly from the board
    layout, which a flat MLP cannot do efficiently.

    Args:
        board_shape:  (rows, cols) of the game board.
        action_size:  Number of legal actions.
        n_filters:    Number of filters in each conv layer (default 64).
        hidden_size:  Width of the FC heads (default 256).
    """

    def __init__(
        self,
        board_shape: Tuple[int, int],
        action_size: int,
        n_filters: int = 64,
        hidden_size: int = 256,
    ):
        super().__init__()
        rows, cols = board_shape
        self.board_shape = board_shape

        # Three conv layers — each preserves (rows × cols) via padding=1
        self.conv = nn.Sequential(
            nn.Conv2d(3, n_filters, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(n_filters, n_filters * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(n_filters * 2, n_filters * 2, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        conv_flat = n_filters * 2 * rows * cols

        # Dueling streams
        self.value_stream = nn.Sequential(
            nn.Linear(conv_flat, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(conv_flat, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.size(0)
        rows, cols = self.board_shape
        # Reshape flat state to spatial (B, 1, R, C), then split into 3 channels
        board = x.view(batch, 1, rows, cols)
        own   = (board > 0.5).float()                       # own pieces
        opp   = (board < -0.5).float()                      # opponent pieces
        empty = (~(board > 0.5) & ~(board < -0.5)).float()  # empty cells
        spatial  = torch.cat([own, opp, empty], dim=1)      # (B, 3, R, C)

        features = self.conv(spatial).view(batch, -1)       # flatten
        value     = self.value_stream(features)             # (B, 1)
        advantage = self.advantage_stream(features)         # (B, A)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class CnnQNetwork(nn.Module):
    """
    Convolutional Q-network without the Dueling decomposition.

    Same 3-channel spatial encoding and conv backbone as CnnDuelingQNetwork,
    but uses a single flat FC head that outputs Q(s,a) directly.
    Used in ablation studies to isolate the contribution of the Dueling stream.
    """

    def __init__(
        self,
        board_shape: Tuple[int, int],
        action_size: int,
        n_filters: int = 64,
        hidden_size: int = 256,
    ):
        super().__init__()
        rows, cols = board_shape
        self.board_shape = board_shape

        self.conv = nn.Sequential(
            nn.Conv2d(3, n_filters, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(n_filters, n_filters * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(n_filters * 2, n_filters * 2, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        conv_flat = n_filters * 2 * rows * cols
        self.q_head = nn.Sequential(
            nn.Linear(conv_flat, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.size(0)
        rows, cols = self.board_shape
        board = x.view(batch, 1, rows, cols)
        own   = (board > 0.5).float()
        opp   = (board < -0.5).float()
        empty = (~(board > 0.5) & ~(board < -0.5)).float()
        spatial  = torch.cat([own, opp, empty], dim=1)
        features = self.conv(spatial).view(batch, -1)
        return self.q_head(features)


# ===========================================================================
# Replay buffers
# ===========================================================================

class ReplayBuffer:
    """Fixed-capacity circular buffer with uniform random sampling."""

    def __init__(self, capacity: int = 50_000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        valid_next_moves: List[int],
    ) -> None:
        self.buffer.append((state, action, reward, next_state, done, valid_next_moves))

    def sample(self, batch_size: int, beta: float = 0.4):
        """Returns (batch, indices=None, is_weights=None)."""
        return random.sample(self.buffer, batch_size), None, None

    def update_priorities(self, indices, td_errors) -> None:
        pass   # no-op for uniform sampling

    def __len__(self) -> int:
        return len(self.buffer)


class _SumTree:
    """
    Binary sum-tree: O(log N) priority updates and stratified sampling.

    Layout (capacity=4 example, 7 nodes total):
      internal nodes: indices 0, 1, 2
      leaf nodes:     indices 3, 4, 5, 6
    Each internal node holds the sum of its subtree.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data: List = [None] * capacity
        self._write = 0          # circular write pointer into data[]
        self.n_entries = 0

    def _propagate(self, idx: int, change: float) -> None:
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    @property
    def total(self) -> float:
        return float(self.tree[0])

    def add(self, priority: float, data) -> None:
        leaf = self._write + self.capacity - 1
        self.data[self._write] = data
        self._set(leaf, priority)
        self._write = (self._write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def _set(self, leaf_idx: int, priority: float) -> None:
        change = priority - self.tree[leaf_idx]
        self.tree[leaf_idx] = priority
        self._propagate(leaf_idx, change)

    def update(self, leaf_idx: int, priority: float) -> None:
        """Update a leaf priority by its tree index."""
        self._set(leaf_idx, priority)

    def retrieve(self, s: float) -> Tuple[int, float]:
        """
        Walk down the tree to find the leaf whose cumulative priority ≥ s.
        Returns (leaf_tree_idx, priority).
        """
        idx = 0
        while idx < self.capacity - 1:   # while internal node
            left = 2 * idx + 1
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = left + 1
        return idx, self.tree[idx]

    def min_leaf_priority(self) -> float:
        """Minimum non-zero priority among stored transitions."""
        leaves = self.tree[self.capacity - 1: self.capacity - 1 + self.n_entries]
        positive = leaves[leaves > 0.0]
        return float(positive.min()) if len(positive) > 0 else 1.0


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay (PER).

    Transitions sampled ∝ |TD-error + ε|^α.
    Returns importance-sampling weights w_i = (N·P_i)^{-β} / max_j(w_j)
    to correct for the non-uniform sampling bias.
    β is annealed externally (passed to `sample`).
    """

    def __init__(
        self,
        capacity: int = 50_000,
        alpha: float = 0.6,
        epsilon: float = 1e-6,
    ):
        self.tree = _SumTree(capacity)
        self.alpha = alpha
        self.epsilon = epsilon
        self._max_priority = 1.0     # new transitions receive max priority

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        valid_next_moves: List[int],
    ) -> None:
        self.tree.add(self._max_priority,
                      (state, action, reward, next_state, done, valid_next_moves))

    def sample(self, batch_size: int, beta: float = 0.4):
        """
        Stratified sampling across batch_size equal segments of [0, total].

        Returns:
            batch       — list of (s, a, r, s', done, valid_next) tuples
            leaf_indices — list of tree leaf indices (needed for priority update)
            is_weights   — float32 array shape (batch_size,) for loss scaling
        """
        batch, leaf_indices, weights = [], [], []
        total = self.tree.total
        N = self.tree.n_entries
        segment = total / batch_size
        min_p = self.tree.min_leaf_priority()
        # Pre-compute denominator: max IS weight = (N * min_prob)^{-beta}
        max_weight = (N * (min_p / total)) ** (-beta)

        for i in range(batch_size):
            s = random.uniform(segment * i, segment * (i + 1))
            leaf_idx, priority = self.tree.retrieve(s)
            prob = priority / total
            w = (N * prob) ** (-beta) / max_weight
            data_idx = leaf_idx - self.tree.capacity + 1
            batch.append(self.tree.data[data_idx])
            leaf_indices.append(leaf_idx)
            weights.append(w)

        return batch, leaf_indices, np.array(weights, dtype=np.float32)

    def update_priorities(self, leaf_indices: List[int], td_errors: np.ndarray) -> None:
        for idx, err in zip(leaf_indices, td_errors):
            p = float((abs(err) + self.epsilon) ** self.alpha)
            self._max_priority = max(self._max_priority, p)
            self.tree.update(idx, p)

    def __len__(self) -> int:
        return self.tree.n_entries


# ===========================================================================
# DQN Agent
# ===========================================================================

class DQNAgent:
    """
    DQN agent.  All six improvements are enabled by default.

    Backward-compatible: `load()` silently falls back to random weights when
    the checkpoint architecture (e.g. vanilla DQNetwork) doesn't match the
    current agent (e.g. DuelingDQNetwork).  Retrain to get full benefit.
    """

    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_sizes: Tuple[int, ...] = (256, 256),
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9995,
        buffer_capacity: int = 50_000,
        batch_size: int = 64,
        min_buffer_size: int = 1_000,
        target_update_freq: int = 500,    # used only when tau == 0
        device: Optional[str] = None,
        # ---- Improvements -----------------------------------------------
        use_double_dqn: bool = True,
        tau: float = 0.005,               # 0 → hard copy every target_update_freq steps
        use_dueling: bool = True,
        use_per: bool = True,
        per_alpha: float = 0.6,
        per_beta_start: float = 0.4,
        per_beta_steps: int = 100_000,    # anneal beta → 1.0 over this many grad steps
        per_epsilon: float = 1e-6,
        n_step: int = 1,                  # multi-step TD; 1 = standard 1-step DQN
        # ---- CNN architecture -------------------------------------------
        use_cnn: bool = False,
        board_shape: Optional[Tuple[int, int]] = None,   # (rows, cols) required when use_cnn=True
        cnn_filters: int = 64,
        cnn_hidden: int = 256,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self._hidden_sizes = hidden_sizes
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.min_buffer_size = min_buffer_size
        self.target_update_freq = target_update_freq
        self.use_double_dqn = use_double_dqn
        self.tau = tau
        self.use_dueling = use_dueling
        self.use_per = use_per
        self.per_beta_start = per_beta_start
        self.per_beta_steps = per_beta_steps
        self.n_step = max(1, int(n_step))
        self.use_cnn = use_cnn
        self._board_shape = board_shape
        self._cnn_filters = cnn_filters
        self._cnn_hidden = cnn_hidden

        if use_cnn and board_shape is None:
            raise ValueError("board_shape=(rows, cols) is required when use_cnn=True")

        # Device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Networks
        if use_cnn:
            CnnNetClass = CnnDuelingQNetwork if use_dueling else CnnQNetwork
            self.policy_net = CnnNetClass(
                board_shape, action_size, n_filters=cnn_filters, hidden_size=cnn_hidden
            ).to(self.device)
            self.target_net = CnnNetClass(
                board_shape, action_size, n_filters=cnn_filters, hidden_size=cnn_hidden
            ).to(self.device)
        else:
            NetClass = DuelingDQNetwork if use_dueling else DQNetwork
            self.policy_net = NetClass(state_size, action_size, hidden_sizes).to(self.device)
            self.target_net = NetClass(state_size, action_size, hidden_sizes).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        # Huber (smooth-L1) loss, reduction='none' for per-sample IS weighting
        self.loss_fn = nn.SmoothL1Loss(reduction="none")

        # Replay buffer
        if use_per:
            self.replay_buffer: ReplayBuffer = PrioritizedReplayBuffer(
                capacity=buffer_capacity,
                alpha=per_alpha,
                epsilon=per_epsilon,
            )
        else:
            self.replay_buffer = ReplayBuffer(buffer_capacity)

        # N-step return buffer — accumulates transitions before pushing to replay
        # Using a plain list (not deque) so we can index into it for G computation
        self._nstep_buf: List[Any] = []

        # Diagnostics
        self.training_steps: int = 0
        self.episodes_trained: int = 0
        self.recent_losses: deque = deque(maxlen=1000)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, game, player: int, training: bool = False) -> int:
        """Epsilon-greedy with vectorised illegal-action masking."""
        valid_moves = game.get_valid_moves()

        if training and random.random() < self.epsilon:
            return random.choice(valid_moves)

        state = game.get_state_array(player)
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        self.policy_net.eval()
        with torch.no_grad():
            q_vals = self.policy_net(state_t).squeeze().cpu().numpy()
        self.policy_net.train()

        # Vectorised masking: set invalid positions to -1e9 in one op
        masked = np.full(self.action_size, -1e9, dtype=np.float32)
        masked[valid_moves] = q_vals[valid_moves]
        return int(np.argmax(masked))

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _push_nstep(self, start: int) -> None:
        """
        Push the transition at `start` index in _nstep_buf with its n-step return.

        G = Σ_{k=0}^{len-start-1} γ^k * r_{start+k}
        Bootstrap from the last buffered transition's next_state.
        """
        buf = self._nstep_buf[start:]
        if not buf:
            return
        s0, a0 = buf[0][0], buf[0][1]
        G = 0.0
        gamma_pow = 1.0
        for _, _, r, _, _, _ in buf:
            G += gamma_pow * r
            gamma_pow *= self.gamma
        last = buf[-1]
        self.replay_buffer.push(s0, a0, G, last[3], last[4], last[5])

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        valid_next_moves: List[int],
    ) -> None:
        """
        Buffer this transition; push n-step compressed transitions to replay.

        When n_step == 1, this reduces to a direct push (original behaviour).
        When n_step > 1:
          - Accumulate transitions in _nstep_buf.
          - Each time the buffer reaches n_step entries, push the oldest entry
            with its n-step return to the main replay buffer.
          - On episode end (done=True), flush all remaining buffered entries
            with their partial n-step returns.
        """
        if self.n_step == 1:
            self.replay_buffer.push(state, action, reward, next_state, done, valid_next_moves)
            return

        self._nstep_buf.append((state, action, reward, next_state, done, valid_next_moves))

        if len(self._nstep_buf) >= self.n_step:
            # Push the oldest transition with its full n-step return
            self._push_nstep(0)
            self._nstep_buf.pop(0)

        if done:
            # Flush remaining transitions with partial n-step returns
            for i in range(len(self._nstep_buf)):
                self._push_nstep(i)
            self._nstep_buf.clear()

    def replay(self) -> Optional[float]:
        """
        Sample a mini-batch and perform one gradient update.

        Returns TD loss for this update, or None if buffer is not yet full enough.
        """
        if len(self.replay_buffer) < self.min_buffer_size:
            return None

        # ---- Anneal PER beta -------------------------------------------
        beta = min(
            1.0,
            self.per_beta_start
            + (1.0 - self.per_beta_start) * self.training_steps / self.per_beta_steps,
        )

        batch, per_indices, is_weights = self.replay_buffer.sample(self.batch_size, beta=beta)
        states, actions, rewards, next_states, dones, valid_nexts = zip(*batch)

        states_t      = torch.FloatTensor(np.array(states)).to(self.device)
        actions_t     = torch.LongTensor(actions).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones_t       = torch.FloatTensor(dones).to(self.device)

        # ---- Current Q(s, a) from policy network -----------------------
        current_q = (
            self.policy_net(states_t)
            .gather(1, actions_t.unsqueeze(1))
            .squeeze(1)
        )

        # ---- Target Q --------------------------------------------------
        with torch.no_grad():
            # Vectorised illegal-action masking for next states
            mask = torch.full(
                (len(valid_nexts), self.action_size), -1e9, device=self.device
            )
            for i, moves in enumerate(valid_nexts):
                if moves:
                    mask[i, moves] = 0.0

            if self.use_double_dqn:
                # Double DQN: policy net picks best action, target net evaluates it
                next_q_policy = self.policy_net(next_states_t) + mask
                best_actions  = next_q_policy.argmax(dim=1, keepdim=True)
                max_next_q    = self.target_net(next_states_t).gather(1, best_actions).squeeze(1)
            else:
                next_q_all = self.target_net(next_states_t) + mask
                max_next_q = next_q_all.max(dim=1)[0]

            # γ^n discount for n-step returns; n=1 → standard γ
            target_q = rewards_t + (self.gamma ** self.n_step) * max_next_q * (1.0 - dones_t)

        # ---- Huber loss (optionally scaled by PER IS weights) ----------
        elementwise_loss = self.loss_fn(current_q, target_q)   # shape (B,)

        if is_weights is not None:
            weights_t = torch.FloatTensor(is_weights).to(self.device)
            loss = (weights_t * elementwise_loss).mean()
        else:
            loss = elementwise_loss.mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # ---- Update PER priorities with raw TD errors ------------------
        if per_indices is not None:
            td_errors = (current_q.detach() - target_q).abs().cpu().numpy()
            self.replay_buffer.update_priorities(per_indices, td_errors)

        # ---- Target network update -------------------------------------
        if self.tau > 0.0:
            # Soft Polyak averaging every gradient step
            for tp, pp in zip(self.target_net.parameters(),
                               self.policy_net.parameters()):
                tp.data.copy_(self.tau * pp.data + (1.0 - self.tau) * tp.data)
        elif self.training_steps % self.target_update_freq == 0:
            # Hard copy every target_update_freq steps
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # ---- Epsilon decay (per gradient step) -------------------------
        # Decay is applied every replay() call (i.e. every gradient step)
        # rather than every episode.  The effective per-episode decay is
        # approximately epsilon_decay^(avg_grad_steps_per_episode).
        # With replay_freq=4 and ~10 steps/episode, that is ~2.5 gradient
        # steps/episode, giving a per-episode factor of ≈ epsilon_decay^2.5.
        # This is intentional: tying exploration to learning progress means
        # epsilon falls as the buffer fills and updates become useful.
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        self.training_steps += 1
        loss_val = float(loss.item())
        self.recent_losses.append(loss_val)
        return loss_val

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "policy_state_dict":    self.policy_net.state_dict(),
                "target_state_dict":    self.target_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epsilon":              self.epsilon,
                "training_steps":       self.training_steps,
                "episodes_trained":     self.episodes_trained,
                "state_size":           self.state_size,
                "action_size":          self.action_size,
                # Architecture metadata for safe reloading
                "hidden_sizes":         self._hidden_sizes,
                "use_dueling":          self.use_dueling,
                "use_double_dqn":       self.use_double_dqn,
                "use_per":              self.use_per,
                # CNN metadata
                "use_cnn":              self.use_cnn,
                "board_shape":          self._board_shape,
                "cnn_filters":          self._cnn_filters,
                "cnn_hidden":           self._cnn_hidden,
                # N-step metadata
                "n_step":               self.n_step,
            },
            path,
        )

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        # Check for CNN architecture mismatch (CNN vs MLP cannot share weights)
        ckpt_use_cnn = checkpoint.get("use_cnn", False)
        if ckpt_use_cnn != self.use_cnn:
            print(
                f"  [DQN load] Architecture mismatch (checkpoint use_cnn={ckpt_use_cnn}, "
                f"agent use_cnn={self.use_cnn}) — starting with fresh network weights."
            )
        else:
            try:
                self.policy_net.load_state_dict(checkpoint["policy_state_dict"])
                self.target_net.load_state_dict(checkpoint["target_state_dict"])
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            except RuntimeError:
                print(
                    "  [DQN load] Architecture mismatch — "
                    "starting with fresh network weights (retrain to restore performance)."
                )
        self.epsilon          = checkpoint.get("epsilon", self.epsilon_min)
        self.training_steps   = checkpoint.get("training_steps", 0)
        self.episodes_trained = checkpoint.get("episodes_trained", 0)
        self.n_step           = checkpoint.get("n_step", 1)

    def __repr__(self) -> str:
        feats = []
        if self.use_cnn:        feats.append("CNN")
        if self.use_double_dqn: feats.append("Double")
        if self.use_cnn or self.use_dueling: feats.append("Dueling")
        if self.use_per:        feats.append("PER")
        if self.n_step > 1:     feats.append(f"{self.n_step}-step")
        feat_str = "+".join(feats) if feats else "Vanilla"
        return (
            f"DQNAgent({feat_str}, state={self.state_size}, "
            f"actions={self.action_size}, eps={self.epsilon:.4f}, "
            f"steps={self.training_steps})"
        )
