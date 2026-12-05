import pytest
import torch

from app.agent.q_network import QNetwork


def test_forward_batched_and_unbatched_shapes():
    net = QNetwork(obs_dim=6, action_dim=5, hidden_dims=(32, 16))
    batched = torch.zeros((4, 6), dtype=torch.float32)
    out_batched = net(batched)
    assert out_batched.shape == (4, 5)
    assert torch.isfinite(out_batched).all()

    single = torch.zeros(6, dtype=torch.float32)
    out_single = net(single)
    assert out_single.shape == (5,)


def test_gradient_flows_to_parameters():
    net = QNetwork(obs_dim=6, action_dim=5)
    x = torch.randn((8, 6))
    loss = net(x).sum()
    loss.backward()
    assert all(p.grad is not None for p in net.parameters())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"obs_dim": 0, "action_dim": 5},
        {"obs_dim": 6, "action_dim": 0},
        {"obs_dim": 6, "action_dim": 5, "hidden_dims": ()},
        {"obs_dim": 6, "action_dim": 5, "hidden_dims": (32, 0)},
    ],
)
def test_invalid_qnetwork_args_raise(kwargs):
    with pytest.raises(ValueError):
        QNetwork(**kwargs)
