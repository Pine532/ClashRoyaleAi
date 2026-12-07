"""The two placement passes of a PPO minibatch run as one call (TODO 26, fix 3; measured, not adopted).

forward_sequence's chosen-card and coverage-card placement maps came from two calls of the placement head;
they are now one call on the two row sets stacked. Measured 2026-12-06: the same cells are masked, the
forward maps agree to float32 roundoff (bit-identical at a 10x4 minibatch, 5e-8 of 0.12 at 6x3: a batched
kernel may round differently), the gradients too (worst relative norm gap 1e-6 CPU, 2.5e-7 MPS), and after one
full update (32 Adam steps, which rescale near-zero gradients) the weights differ by up to 5% of the largest
change. An MPS iteration was no faster (546/510/474 vs 539/495/469 updates/h), so this is not adopted.
"""
import torch

from python_ai.models.net import MicroRoyaleNet


def _inputs(net, L=6, B=3):
    g = torch.Generator().manual_seed(1)
    obs = torch.rand(L, B, net.spatial_size + net.scalar_size, generator=g)
    f, e, s, h = net.extract_features_hires(obs.reshape(L * B, -1))
    idx = torch.randint(0, net.hand_size, (L, B), generator=torch.Generator().manual_seed(2))
    idx2 = torch.randint(0, net.hand_size, (L, B), generator=torch.Generator().manual_seed(3))
    common = dict(feats_seq=f.view(L, B, -1), card_embeds_seq=e.view(L, B, *e.shape[1:]),
                  spatial_seq=s.view(L, B, *s.shape[1:]), obs_seq=obs,
                  card_mask_seq=torch.ones(L, B, net.hand_size + 1, dtype=torch.bool),
                  reset_seq=torch.ones(L, B), hidden_state=(torch.zeros(B, 256), torch.zeros(B, 256)),
                  hires_seq=h.view(L, B, *h.shape[1:]), active_rows=torch.arange(0, L * B, 2))
    return common, idx, idx2


def test_one_call_gives_the_two_separate_maps_to_float32_roundoff():
    torch.manual_seed(0)
    net = MicroRoyaleNet()
    common, idx, idx2 = _inputs(net)
    with torch.no_grad():
        both = net.forward_sequence(card_idx_seq=idx, extra_card_idx_seq=idx2, **common)
        alone_a = net.forward_sequence(card_idx_seq=idx, **common)
        alone_b = net.forward_sequence(card_idx_seq=idx2, **common)
    for x, y in ((both[1], alone_a[1]), (both[5], alone_b[1].view_as(both[5]))):
        assert torch.equal(torch.isfinite(x), torch.isfinite(y)), "a different set of masked cells"
        fin = torch.isfinite(x)
        assert torch.allclose(x[fin], y[fin], rtol=1e-5, atol=1e-6)


def test_the_head_runs_once_per_minibatch():
    torch.manual_seed(0)
    net = MicroRoyaleNet()
    common, idx, idx2 = _inputs(net)
    calls = []
    real = net.placement_given_card
    net.placement_given_card = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    with torch.no_grad():
        net.forward_sequence(card_idx_seq=idx, extra_card_idx_seq=idx2, **common)
    assert len(calls) == 1, f"{len(calls)} placement-head calls for the chosen and the coverage card"
