"""Two-train scheduling as a PettingZoo ParallelEnv.

      __________               ___________
     /          \\             /            \\
    /<---ls1-->  \\____lc_____/  <--ls2 -->  \\
    \\            /           \\              /
     \\__________/             \\____________/

Both trains start at 0 and must reach their destinations. The middle segment
of length ``lc`` is shared — both trains there at once is a conflict.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray
from pettingzoo import ParallelEnv

AGENT_IDS: tuple[str, str] = ("train_0", "train_1")
ACTION_STAY: int = 0
ACTION_MOVE: int = 1


@dataclass(frozen=True)
class EnvConfig:
    ls1: int = 3
    lc: int = 3
    ls2: int = 3
    initial_passengers: tuple[float, float] = (1.0, 10.0)
    destinations: tuple[float, float] = (8.0, 8.0)
    time_cost: float = 1.0
    conflict_cost: float = 5.0
    max_steps: int = 200

    @property
    def track_length(self) -> int:
        return self.ls1 + self.lc + self.ls2

    @property
    def middle_low(self) -> int:
        return self.ls1

    @property
    def middle_high(self) -> int:
        return self.ls1 + self.lc


class TwoTrainsEnv(ParallelEnv):  # type: ignore[misc]
    """Per-agent obs: Box(4,) = [own_pos, own_pass, peer_pos, peer_pass] in [-1, 1].

    The peer half is what the model routes through the comm sub-network.
    Action: Discrete(2), 0=stay, 1=move. Both agents stay in ``self.agents``
    until both terminate or ``max_steps`` truncates; terminated agents get
    ignored actions and reward 0.
    """

    metadata = {"name": "two_trains_v0"}

    def __init__(self, config: EnvConfig | None = None) -> None:
        self.config: EnvConfig = config or EnvConfig()
        self.possible_agents: list[str] = list(AGENT_IDS)
        self.agents: list[str] = list(AGENT_IDS)

        passengers = self.config.initial_passengers
        low_pass, high_pass = min(passengers), max(passengers)
        if low_pass == high_pass:
            raise ValueError("initial_passengers must differ to define a priority order")
        if not all(d < self.config.track_length for d in self.config.destinations):
            raise ValueError("destinations must lie within the track")

        self._pos_low: float = 0.0
        self._pos_high: float = float(self.config.track_length - 1)
        self._pass_low: float = float(low_pass)
        self._pass_high: float = float(high_pass)

        self._positions: NDArray[np.float32] = np.zeros(2, dtype=np.float32)
        self._passengers: NDArray[np.float32] = np.array(passengers, dtype=np.float32)
        self._terminated: NDArray[np.bool_] = np.zeros(2, dtype=bool)
        self._step_count: int = 0

    @functools.cache  # noqa: B019 — agent IDs are static
    def observation_space(self, agent: str) -> gym.Space:
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

    @functools.cache  # noqa: B019
    def action_space(self, agent: str) -> gym.Space:
        return gym.spaces.Discrete(2)

    def _normalize(self, value: float, low: float, high: float) -> float:
        mean = 0.5 * (high + low)
        return 2.0 * (value - mean) / (high - low)

    def _observe(self, agent_idx: int) -> NDArray[np.float32]:
        peer_idx = 1 - agent_idx
        return np.array(
            [
                self._normalize(self._positions[agent_idx], self._pos_low, self._pos_high),
                self._normalize(self._passengers[agent_idx], self._pass_low, self._pass_high),
                self._normalize(self._positions[peer_idx], self._pos_low, self._pos_high),
                self._normalize(self._passengers[peer_idx], self._pass_low, self._pass_high),
            ],
            dtype=np.float32,
        )

    def _observations(self) -> dict[str, NDArray[np.float32]]:
        return {agent: self._observe(i) for i, agent in enumerate(AGENT_IDS)}

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray[np.float32]], dict[str, dict[str, Any]]]:
        if seed is not None:
            np.random.seed(seed)
        self.agents = list(AGENT_IDS)
        self._positions[:] = 0.0
        self._passengers[:] = np.array(self.config.initial_passengers, dtype=np.float32)
        self._terminated[:] = False
        self._step_count = 0
        return self._observations(), {a: {} for a in AGENT_IDS}

    def _in_middle(self, position: float) -> bool:
        return self.config.middle_low <= position < self.config.middle_high

    def _step_one(self, idx: int, action: int) -> float:
        if self._terminated[idx]:
            return 0.0
        passengers = float(self._passengers[idx])
        # Staying costs 2×, moving costs 1× — the extra ×(1-action) charges idle delay.
        cost = passengers * self.config.time_cost * (1.0 + (1 - action))
        self._positions[idx] += action
        if self._positions[idx] >= self.config.destinations[idx]:
            self._terminated[idx] = True
            return 0.0
        return -cost

    def _conflict_penalty(self) -> tuple[float, float]:
        p0, p1 = float(self._positions[0]), float(self._positions[1])
        if not (self._in_middle(p0) and self._in_middle(p1)):
            return 0.0, 0.0
        c = self.config.conflict_cost
        # FIXME: asymmetric — the ahead train eats the heavier 10× penalty,
        # which contradicts the README's "punish the blocker" intent. Revisit.
        if p0 > p1:
            return -10.0 * c, -1.0 * c
        return -1.0 * c, 0.0

    def step(
        self,
        actions: dict[str, int],
    ) -> tuple[
        dict[str, NDArray[np.float32]],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        rewards: dict[str, float] = {a: 0.0 for a in AGENT_IDS}
        for i, agent in enumerate(AGENT_IDS):
            act = int(actions.get(agent, 0))
            rewards[agent] += self._step_one(i, act)

        pen0, pen1 = self._conflict_penalty()
        rewards[AGENT_IDS[0]] += pen0
        rewards[AGENT_IDS[1]] += pen1

        self._step_count += 1
        truncated = self._step_count >= self.config.max_steps
        terminations = {a: bool(self._terminated[i]) for i, a in enumerate(AGENT_IDS)}
        truncations = {a: truncated for a in AGENT_IDS}

        if all(terminations.values()) or truncated:
            self.agents = []
        else:
            self.agents = list(AGENT_IDS)

        infos: dict[str, dict[str, Any]] = {a: {} for a in AGENT_IDS}
        return self._observations(), rewards, terminations, truncations, infos

    def render(self) -> None:
        raise NotImplementedError("Use commarl.render.Renderer with env.snapshot().")

    def close(self) -> None:
        pass

    def snapshot(self) -> dict[str, Any]:
        """State snapshot consumed by ``commarl.render.Renderer``."""
        c = self.config
        return {
            "ls1": c.ls1,
            "lc": c.lc,
            "ls2": c.ls2,
            "positions": self._positions.copy(),
            "passengers": self._passengers.copy(),
            "destinations": np.array(c.destinations),
            "terminated": self._terminated.copy(),
            "step": self._step_count,
            "in_conflict": (
                self._in_middle(self._positions[0]) and self._in_middle(self._positions[1])
            ),
        }
