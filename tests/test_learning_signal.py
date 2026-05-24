"""Trained policy should match or beat forward-only (which always conflicts)."""

from __future__ import annotations

from pathlib import Path

import pytest

from commarl.config import TrainConfig
from commarl.env import EnvConfig
from commarl.simulate import PolicyMode, simulate
from commarl.train import train


@pytest.mark.slow
def test_trained_no_worse_than_forward(tmp_path: Path) -> None:
    cfg = TrainConfig(
        env=EnvConfig(max_steps=60),
        warmup_episodes=20,
        total_target_updates=30,
        episodes_per_target_update=4,
        grad_steps_per_episode=4,
        batch_size=32,
        buffer_capacity=5000,
        checkpoint_every=5,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_path=str(tmp_path / "log.dat"),
    )
    train(cfg, verbose=False)

    trained_total = 0.0
    forward_total = 0.0
    n = 5
    for _ in range(n):
        returns, _ = simulate(
            cfg,
            mode=PolicyMode.TRAINED,
            checkpoint_tag=cfg.total_target_updates - 1,
        )
        trained_total += sum(returns.values())
        returns_f, _ = simulate(cfg, mode=PolicyMode.FORWARD)
        forward_total += sum(returns_f.values())

    assert trained_total >= forward_total - 1e-3, (
        f"trained_total={trained_total} forward_total={forward_total}"
    )
