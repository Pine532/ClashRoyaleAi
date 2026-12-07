"""The rollout's host-side helpers compute exactly what they replace (TODO 26, fix 2).

The whole-loop proof is python_ai/tools/rollout_equivalence.py (recorded env outputs replayed through the old
and the new loop: identical actions, buffer rows, updates and weights, on CPU and MPS). These pin the pieces.
"""
import pytest
import torch
from torch.distributions import Categorical

from python_ai.rl.base_trainer import categorical_log_prob
from python_ai.rl.buffer import RolloutBuffer
from python_ai.rl.sampling import sample_categorical, sample_categorical_with_host

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def _logits(device, rows=64, n=612, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, n, generator=g) * 3.0
    x[:, ::7] = float("-inf")                 # masked arms, as the placement head produces
    return x.to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", [5, 612])
def test_the_log_prob_is_categoricals_bit_for_bit(device, n):
    logits = _logits(device, n=n)
    torch.manual_seed(1)
    value = sample_categorical(logits)
    expected = Categorical(logits=logits).log_prob(value)
    assert torch.equal(categorical_log_prob(logits, value), expected)


@pytest.mark.parametrize("device", DEVICES)
def test_the_host_copy_is_the_same_draw(device):
    logits = _logits(device)
    torch.manual_seed(7)
    before = sample_categorical(logits)
    torch.manual_seed(7)
    on_device, host = sample_categorical_with_host(logits)
    assert on_device.device.type == logits.device.type and host.device.type == "cpu"
    assert torch.equal(on_device.cpu(), before.cpu()) and torch.equal(host, before.cpu())


@pytest.mark.parametrize("device", DEVICES)
def test_drain_moves_every_field_to_the_device_unchanged(device):
    buf = RolloutBuffer(("a", "b"))
    rows = [(torch.randn(3), torch.arange(3)) for _ in range(4)]
    for a, b in rows:
        buf.add(a=a, b=b)
    out = buf.drain(torch.device(device))
    assert {t.device.type for t in out.values()} == {device}
    assert torch.equal(out["a"].cpu(), torch.stack([a for a, _ in rows]))
    assert torch.equal(out["b"].cpu(), torch.stack([b for _, b in rows]))
    assert len(buf) == 0


def test_drain_without_a_device_keeps_the_old_behaviour():
    buf = RolloutBuffer(("a",))
    buf.add(a=torch.ones(2))
    out = buf.drain()
    assert out["a"].device.type == "cpu" and out["a"].shape == (1, 2)
