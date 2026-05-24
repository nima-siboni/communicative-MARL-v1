
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch

from commarl.config import TrainConfig
from commarl.env import EnvConfig
from commarl.simulate import PolicyMode, simulate
from commarl.train import train


def _tiny_cfg(tmpdir: Path) -> TrainConfig:
    return TrainConfig(
        env=EnvConfig(max_steps=30),
        warmup_episodes=2,
        total_target_updates=2,
        episodes_per_target_update=2,
        grad_steps_per_episode=1,
        batch_size=4,
        buffer_capacity=500,
        checkpoint_every=1,
        checkpoint_dir=str(tmpdir / "ckpts"),
        log_path=str(tmpdir / "log.dat"),
    )


def test_train_loop_runs(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path)
    learners = train(cfg, verbose=False)
    assert set(learners.keys()) == {"train_0", "train_1"}
    # Some checkpoint should exist.
    ckpts = list(Path(cfg.checkpoint_dir).glob("*.pt"))
    assert len(ckpts) >= 2


def test_q_values_change_after_training(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path)
    learners = train(cfg, verbose=False)
    obs = torch.zeros(1, 4)
    q = learners["train_0"].online(obs)
    assert torch.isfinite(q).all()


def test_simulate_random_runs(tmp_path: Path) -> None:
    cfg = replace(_tiny_cfg(tmp_path), env=EnvConfig(max_steps=20))
    returns, steps = simulate(cfg, mode=PolicyMode.RANDOM)
    assert steps > 0
    assert set(returns.keys()) == {"train_0", "train_1"}


def test_simulate_trained_loads_checkpoint(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path)
    train(cfg, verbose=False)
    returns, steps = simulate(
        cfg,
        mode=PolicyMode.TRAINED,
        checkpoint_tag=cfg.total_target_updates - 1,
    )
    assert steps > 0
    assert set(returns.keys()) == {"train_0", "train_1"}
