"""Per-agent Q-network: observation → Q-values for all actions.

    obs [own_pos, own_pass, peer_pos, peer_pass]
        │                       │
        │                       ▼
        │                   CommNet   (peer state → compact message ∈ R^k)
        │                       │
        ▼                       ▼
        └── concat(own, msg) ───┘
                  │
                  ▼
            DecisionNet  →  Q ∈ R^n_actions
"""

from __future__ import annotations

import copy
from collections.abc import Iterator

import torch
from torch import nn


class CommNet(nn.Module):
    """Peer state → compact message."""

    def __init__(self, peer_state_dim: int, message_dim: int, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(peer_state_dim, peer_state_dim),
            nn.Linear(peer_state_dim, hidden),
            nn.Sigmoid(),
            nn.Linear(hidden, hidden),
            nn.Sigmoid(),
            nn.Linear(hidden, hidden),
            nn.Sigmoid(),
            nn.Linear(hidden, message_dim),
        )

    def forward(self, peer_state: torch.Tensor) -> torch.Tensor:
        return self.net(peer_state)


class DecisionNet(nn.Module):
    """(own_state, message) → Q-values."""

    def __init__(self, own_state_dim: int, message_dim: int, n_actions: int) -> None:
        super().__init__()
        in_dim = own_state_dim + message_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, n_actions),
        )

    def forward(self, own_state: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([own_state, message], dim=-1))


class AgentQNet(nn.Module):
    """observation → Q-values, via CommNet on the peer half + DecisionNet."""

    def __init__(
        self,
        *,
        own_state_dim: int = 2,
        peer_state_dim: int = 2,
        message_dim: int = 1,
        n_actions: int = 2,
        init_seed: int | None = None,
    ) -> None:
        super().__init__()
        self.own_state_dim = own_state_dim
        self.peer_state_dim = peer_state_dim
        self.message_dim = message_dim
        self.n_actions = n_actions
        if init_seed is not None:
            torch.manual_seed(init_seed)
        self.comm = CommNet(peer_state_dim, message_dim)
        self.decision = DecisionNet(own_state_dim, message_dim, n_actions)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        own = observation[..., : self.own_state_dim]
        peer = observation[..., self.own_state_dim : self.own_state_dim + self.peer_state_dim]
        message = self.comm(peer)
        return self.decision(own, message)


def make_target_network(net: AgentQNet) -> AgentQNet:
    """Frozen deep copy for use as a Q-target."""
    target = copy.deepcopy(net)
    for p in target.parameters():
        p.requires_grad_(False)
    return target


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """target ← (1-τ)·target + τ·source."""
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters(), strict=True):
            tp.data.mul_(1.0 - tau).add_(sp.data, alpha=tau)


def hard_update(target: nn.Module, source: nn.Module) -> None:
    target.load_state_dict(source.state_dict())


def iter_trainable_params(*nets: nn.Module) -> Iterator[nn.Parameter]:
    for net in nets:
        for p in net.parameters():
            if p.requires_grad:
                yield p
