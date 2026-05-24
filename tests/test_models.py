
from __future__ import annotations

import torch

from commarl.models import AgentQNet, CommNet, DecisionNet, make_target_network, soft_update


def test_comm_net_shape() -> None:
    net = CommNet(peer_state_dim=2, message_dim=1)
    out = net(torch.randn(8, 2))
    assert out.shape == (8, 1)


def test_decision_net_shape() -> None:
    net = DecisionNet(own_state_dim=2, message_dim=1, n_actions=2)
    out = net(torch.randn(8, 2), torch.randn(8, 1))
    assert out.shape == (8, 2)


def test_agent_q_net_end_to_end() -> None:
    net = AgentQNet(own_state_dim=2, peer_state_dim=2, message_dim=1, n_actions=2)
    obs = torch.randn(5, 4)
    q = net(obs)
    assert q.shape == (5, 2)


def test_agent_q_net_supports_unbatched() -> None:
    net = AgentQNet(own_state_dim=2, peer_state_dim=2, message_dim=1, n_actions=2)
    q = net(torch.randn(4))
    assert q.shape == (2,)


def test_target_network_starts_identical_but_independent() -> None:
    online = AgentQNet()
    target = make_target_network(online)
    obs = torch.randn(3, 4)
    assert torch.allclose(online(obs), target(obs))
    # Target params should not require grad.
    assert not any(p.requires_grad for p in target.parameters())
    # Mutating online shouldn't drag the target along.
    with torch.no_grad():
        for p in online.parameters():
            p.add_(0.5)
    assert not torch.allclose(online(obs), target(obs))


def test_soft_update_moves_target_toward_source() -> None:
    online = AgentQNet()
    target = make_target_network(online)
    with torch.no_grad():
        for p in online.parameters():
            p.add_(1.0)
    soft_update(target, online, tau=0.5)
    obs = torch.randn(3, 4)
    # After τ=0.5 update, target output should be closer to online than before.
    assert not torch.allclose(target(obs), online(obs))
