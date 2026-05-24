
from __future__ import annotations

import numpy as np
import pytest

from commarl.env import ACTION_MOVE, ACTION_STAY, AGENT_IDS, EnvConfig, TwoTrainsEnv


def _make_env() -> TwoTrainsEnv:
    return TwoTrainsEnv(EnvConfig())


def test_reset_returns_obs_and_info_dicts() -> None:
    env = _make_env()
    obs, infos = env.reset(seed=0)
    assert set(obs.keys()) == set(AGENT_IDS)
    assert set(infos.keys()) == set(AGENT_IDS)
    for a in AGENT_IDS:
        assert obs[a].shape == (4,)
        assert obs[a].dtype == np.float32


def test_observation_in_normalized_range() -> None:
    env = _make_env()
    obs, _ = env.reset(seed=0)
    for a in AGENT_IDS:
        assert np.all(obs[a] >= -1.0 - 1e-6)
        assert np.all(obs[a] <= 1.0 + 1e-6)


def test_step_returns_five_dicts_with_all_agents() -> None:
    env = _make_env()
    env.reset(seed=0)
    actions = {a: ACTION_MOVE for a in AGENT_IDS}
    obs, rew, term, trunc, info = env.step(actions)
    for d in (obs, rew, term, trunc, info):
        assert set(d.keys()) == set(AGENT_IDS)


def test_move_advances_position_by_one() -> None:
    env = _make_env()
    env.reset(seed=0)
    env.step({"train_0": ACTION_MOVE, "train_1": ACTION_STAY})
    snap = env.snapshot()
    assert snap["positions"][0] == 1.0
    assert snap["positions"][1] == 0.0


def test_terminates_at_destination() -> None:
    env = _make_env()
    env.reset(seed=0)
    # Both move forward every step until both terminate or max_steps.
    for _ in range(env.config.max_steps):
        _, _, term, trunc, _ = env.step({a: ACTION_MOVE for a in AGENT_IDS})
        if all(term.values()):
            break
    else:
        pytest.fail("episode should terminate within max_steps")
    snap = env.snapshot()
    assert snap["terminated"].all()
    assert env.agents == []


def test_conflict_penalty_only_when_both_in_middle() -> None:
    env = _make_env()
    env.reset(seed=0)
    # Step both forward 3 times -> both at position 3 (middle starts at ls1=3).
    last_rewards: dict[str, float] = {}
    for _ in range(3):
        _, last_rewards, _, _, _ = env.step({a: ACTION_MOVE for a in AGENT_IDS})
    # After step 3, both should be at position 3 -> in middle (both) -> conflict triggered.
    snap = env.snapshot()
    assert snap["in_conflict"], "both trains should be at position 3 (middle)"
    # Conflict penalty should make at least one reward strongly negative.
    assert min(last_rewards.values()) < -env.config.conflict_cost


def test_move_costs_less_than_stay() -> None:
    env = _make_env()
    env.reset(seed=0)
    _, rewards_move, _, _, _ = env.step({a: ACTION_MOVE for a in AGENT_IDS})
    env.reset(seed=0)
    _, rewards_stay, _, _, _ = env.step({a: ACTION_STAY for a in AGENT_IDS})
    for a in AGENT_IDS:
        assert rewards_move[a] > rewards_stay[a], "moving should cost less than staying"


def test_max_steps_truncation() -> None:
    cfg = EnvConfig(max_steps=3)
    env = TwoTrainsEnv(cfg)
    env.reset(seed=0)
    truncated_seen = False
    for _ in range(cfg.max_steps):
        _, _, _, trunc, _ = env.step({a: ACTION_STAY for a in AGENT_IDS})
        if any(trunc.values()):
            truncated_seen = True
    assert truncated_seen
    assert env.agents == []


def test_terminated_agent_does_not_move_further() -> None:
    cfg = EnvConfig()
    env = TwoTrainsEnv(cfg)
    env.reset(seed=0)
    # Move train_0 to destination, hold train_1 at start.
    for _ in range(int(cfg.destinations[0])):
        env.step({"train_0": ACTION_MOVE, "train_1": ACTION_STAY})
    snap_at_term = env.snapshot()
    assert snap_at_term["terminated"][0]
    pos_at_term = snap_at_term["positions"][0]
    # Further moves shouldn't change train_0's position.
    env.step({"train_0": ACTION_MOVE, "train_1": ACTION_STAY})
    assert env.snapshot()["positions"][0] == pos_at_term
