"""Independent DDQN for the two-train env: per-agent Q-net, target, buffer."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict
from torch import nn
from torch.optim import Adam
from torchrl.data import LazyTensorStorage, ReplayBuffer

from commarl.config import TrainConfig
from commarl.env import AGENT_IDS, TwoTrainsEnv
from commarl.models import AgentQNet, hard_update, make_target_network


class AgentLearner:
    """Q-net + target + Adam + replay buffer for one agent."""

    def __init__(
        self,
        agent_id: str,
        *,
        obs_dim: int,
        n_actions: int,
        message_dim: int,
        learning_rate: float,
        buffer_capacity: int,
        gamma: float,
        device: torch.device,
        init_seed: int,
    ) -> None:
        self.agent_id = agent_id
        self.gamma = gamma
        self.device = device
        self.n_actions = n_actions

        own_dim = obs_dim // 2
        peer_dim = obs_dim - own_dim
        self.online = AgentQNet(
            own_state_dim=own_dim,
            peer_state_dim=peer_dim,
            message_dim=message_dim,
            n_actions=n_actions,
            init_seed=init_seed,
        ).to(device)
        self.target = make_target_network(self.online).to(device)
        self.optimizer = Adam(self.online.parameters(), lr=learning_rate)
        self.buffer = ReplayBuffer(storage=LazyTensorStorage(buffer_capacity))

    def store(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        td = TensorDict(
            {
                "obs": torch.as_tensor(obs, dtype=torch.float32),
                "action": torch.tensor(action, dtype=torch.long),
                "reward": torch.tensor(reward, dtype=torch.float32),
                "next_obs": torch.as_tensor(next_obs, dtype=torch.float32),
                "done": torch.tensor(done, dtype=torch.float32),
            },
            batch_size=[],
        )
        self.buffer.add(td)

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, epsilon: float) -> int:
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        q = self.online(obs_t)
        return int(q.argmax(dim=-1).item())

    def update(self, batch_size: int) -> float | None:
        if len(self.buffer) < batch_size:
            return None
        batch = self.buffer.sample(batch_size).to(self.device)

        obs = batch["obs"]
        action = batch["action"]
        reward = batch["reward"]
        next_obs = batch["next_obs"]
        done = batch["done"]

        q_taken = self.online(obs).gather(-1, action.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            next_action = self.online(next_obs).argmax(dim=-1)
            next_q = self.target(next_obs).gather(-1, next_action.unsqueeze(-1)).squeeze(-1)
            target_q = reward + self.gamma * next_q * (1.0 - done)

        loss = nn.functional.mse_loss(q_taken, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def sync_target(self) -> None:
        hard_update(self.target, self.online)


def epsilon_at(round_idx: int, total_rounds: int, cfg: TrainConfig) -> float:
    frac = min(1.0, round_idx / max(1, total_rounds))
    return max(cfg.epsilon_end, cfg.epsilon_start - (cfg.epsilon_start - cfg.epsilon_end) * frac)


def run_episode(
    env: TwoTrainsEnv,
    learners: dict[str, AgentLearner],
    epsilon: float,
    *,
    store: bool,
) -> tuple[dict[str, float], int]:
    """Returns (per-agent returns, step count)."""
    obs, _ = env.reset()
    returns: dict[str, float] = {a: 0.0 for a in AGENT_IDS}
    steps = 0

    while env.agents:
        actions = {a: learners[a].select_action(obs[a], epsilon) for a in env.agents}
        next_obs, rewards, terminations, truncations, _ = env.step(actions)

        if store:
            for a in AGENT_IDS:
                done = terminations[a] or truncations[a]
                learners[a].store(obs[a], actions[a], rewards[a], next_obs[a], done)

        for a in AGENT_IDS:
            returns[a] += rewards[a]
        obs = next_obs
        steps += 1

    return returns, steps


def train(cfg: TrainConfig, *, verbose: bool = True) -> dict[str, AgentLearner]:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = TwoTrainsEnv(cfg.env)
    obs_dim = env.observation_space(AGENT_IDS[0]).shape[0]
    n_actions = int(env.action_space(AGENT_IDS[0]).n)

    learners: dict[str, AgentLearner] = {
        agent_id: AgentLearner(
            agent_id,
            obs_dim=obs_dim,
            n_actions=n_actions,
            message_dim=cfg.message_dim,
            learning_rate=cfg.learning_rates[i],
            buffer_capacity=cfg.buffer_capacity,
            gamma=cfg.gamma,
            device=device,
            init_seed=cfg.seed + i,
        )
        for i, agent_id in enumerate(AGENT_IDS)
    }

    if verbose:
        print(f"[warmup] {cfg.warmup_episodes} random-exploration episodes")
    for _ in range(cfg.warmup_episodes):
        run_episode(env, learners, epsilon=1.0, store=True)

    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    log_rows: list[list[float]] = []

    for round_idx in range(cfg.total_target_updates):
        epsilon = epsilon_at(round_idx, cfg.total_target_updates, cfg)

        for _ in range(cfg.episodes_per_target_update):
            run_episode(env, learners, epsilon=epsilon, store=True)
            for _ in range(cfg.grad_steps_per_episode):
                for learner in learners.values():
                    learner.update(cfg.batch_size)

        for learner in learners.values():
            learner.sync_target()

        if round_idx % cfg.eval_interval == 0:
            avg_returns, avg_steps = _evaluate(env, learners, cfg.eval_episodes)
            log_rows.append([round_idx, *avg_returns.values(), sum(avg_returns.values())])
            if verbose:
                returns_str = ", ".join(f"{a}={v:+.2f}" for a, v in avg_returns.items())
                print(
                    f"[round {round_idx:4d}] ε={epsilon:.3f} steps={avg_steps:.1f} "
                    f"{returns_str} buffer={len(learners[AGENT_IDS[0]].buffer)}"
                )

        if round_idx % cfg.checkpoint_every == 0:
            save_checkpoint(learners, cfg.checkpoint_dir, round_idx)

    save_checkpoint(learners, cfg.checkpoint_dir, cfg.total_target_updates - 1)
    _save_log(log_rows, cfg.log_path)
    return learners


def _evaluate(
    env: TwoTrainsEnv,
    learners: dict[str, AgentLearner],
    n_episodes: int,
) -> tuple[dict[str, float], float]:
    totals: dict[str, float] = {a: 0.0 for a in AGENT_IDS}
    total_steps = 0
    for _ in range(n_episodes):
        ep_returns, ep_steps = run_episode(env, learners, epsilon=0.0, store=False)
        for a, r in ep_returns.items():
            totals[a] += r
        total_steps += ep_steps
    return {a: r / n_episodes for a, r in totals.items()}, total_steps / n_episodes


def save_checkpoint(learners: dict[str, AgentLearner], directory: str, tag: int | str) -> None:
    Path(directory).mkdir(parents=True, exist_ok=True)
    for agent_id, learner in learners.items():
        path = os.path.join(directory, f"{agent_id}-{tag}.pt")
        torch.save(learner.online.state_dict(), path)


def load_checkpoint(
    learners: dict[str, AgentLearner],
    directory: str,
    tag: int | str,
) -> None:
    for agent_id, learner in learners.items():
        path = os.path.join(directory, f"{agent_id}-{tag}.pt")
        state = torch.load(path, map_location=learner.device)
        learner.online.load_state_dict(state)
        learner.sync_target()


def _save_log(rows: list[list[float]], path: str) -> None:
    if not rows:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.array(rows))
