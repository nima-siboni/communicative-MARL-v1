"""Training hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass, field

from commarl.env import EnvConfig


@dataclass(frozen=True)
class TrainConfig:
    env: EnvConfig = field(default_factory=EnvConfig)

    message_dim: int = 1

    gamma: float = 0.98
    learning_rates: tuple[float, float] = (1e-3, 1e-4)
    target_sync_interval: int = 5

    buffer_capacity: int = 50_000
    batch_size: int = 32
    warmup_episodes: int = 50

    total_target_updates: int = 600
    episodes_per_target_update: int = 5
    grad_steps_per_episode: int = 1

    # ε decays linearly from start to end across total_target_updates.
    epsilon_start: float = 0.5
    epsilon_end: float = 0.05

    eval_interval: int = 1
    eval_episodes: int = 2

    checkpoint_dir: str = "runs/checkpoints"
    checkpoint_every: int = 20
    log_path: str = "runs/steps_vs_iteration.dat"

    seed: int = 0
