"""Run a single episode under a trained, random, or forward policy."""

from __future__ import annotations

import random
from enum import Enum
from pathlib import Path

import torch

from commarl.config import TrainConfig
from commarl.env import ACTION_MOVE, AGENT_IDS, TwoTrainsEnv
from commarl.train import AgentLearner, load_checkpoint


class PolicyMode(str, Enum):
    TRAINED = "trained"
    RANDOM = "random"
    FORWARD = "forward"


def _build_learners(cfg: TrainConfig, device: torch.device) -> dict[str, AgentLearner]:
    env = TwoTrainsEnv(cfg.env)
    obs_dim = env.observation_space(AGENT_IDS[0]).shape[0]
    n_actions = int(env.action_space(AGENT_IDS[0]).n)
    return {
        agent_id: AgentLearner(
            agent_id,
            obs_dim=obs_dim,
            n_actions=n_actions,
            message_dim=cfg.message_dim,
            learning_rate=cfg.learning_rates[i],
            buffer_capacity=1,  # unused at inference time
            gamma=cfg.gamma,
            device=device,
            init_seed=cfg.seed + i,
        )
        for i, agent_id in enumerate(AGENT_IDS)
    }


def simulate(
    cfg: TrainConfig,
    *,
    mode: PolicyMode = PolicyMode.TRAINED,
    checkpoint_tag: int | str | None = None,
    render: bool = False,
    save_dir: str | None = None,
) -> tuple[dict[str, float], int]:
    """Returns (per-agent returns, step count)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = TwoTrainsEnv(cfg.env)

    learners: dict[str, AgentLearner] | None = None
    if mode is PolicyMode.TRAINED:
        learners = _build_learners(cfg, device)
        if checkpoint_tag is None:
            raise ValueError("checkpoint_tag is required for TRAINED mode")
        load_checkpoint(learners, cfg.checkpoint_dir, checkpoint_tag)

    renderer = None
    if render:
        from commarl.render import Renderer

        renderer = Renderer()
        if save_dir is not None:
            Path(save_dir).mkdir(parents=True, exist_ok=True)

    obs, _ = env.reset()
    returns: dict[str, float] = {a: 0.0 for a in AGENT_IDS}
    steps = 0

    while env.agents:
        actions: dict[str, int] = {}
        for agent in env.agents:
            if mode is PolicyMode.RANDOM:
                actions[agent] = random.randrange(2)
            elif mode is PolicyMode.FORWARD:
                actions[agent] = ACTION_MOVE
            else:
                assert learners is not None
                actions[agent] = learners[agent].select_action(obs[agent], epsilon=0.0)

        next_obs, rewards, _, _, _ = env.step(actions)

        if renderer is not None:
            renderer.render(env.snapshot(), save_dir=save_dir)

        for a in AGENT_IDS:
            returns[a] += rewards[a]
        obs = next_obs
        steps += 1

    if renderer is not None:
        renderer.close()

    return returns, steps
