"""kra209: sharp read beside the delta-rule read (mix_sharp_blocks) - a softmax over the block's own keys in a bounded window,
added through a per-head gain that starts at zero."""
import platypus  # noqa: F401
import pytest
import torch
from platypus.config import Config


def _cfg(**kw):
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024
    for k, v in kw.items(): setattr(c, k, v)
    return c


def test_off_by_default():
    assert tuple(Config().mix_sharp_blocks) == () and int(Config().mix_sharp_window) == 256


@pytest.mark.parametrize('mq', [False, True])
def test_trunk_unchanged_at_init(mq):
    from platypus.model import Model
    c0 = _cfg(mix_query=mq); c1 = _cfg(mix_query=mq, mix_sharp_blocks=(1,), mix_sharp_window=16)
    torch.manual_seed(2); m0 = Model(c0); torch.manual_seed(2); m1 = Model(c1)
    m1.load_state_dict(m0.state_dict(), strict=False); m0.eval(); m1.eval()
    x = torch.randint(0, 256, (2, 48))
    with torch.no_grad(): assert torch.allclose(m0.features(x), m1.features(x), atol=1e-5)
    names = [n for n, _ in m1.named_parameters()]
    assert 'blocks.1.sh_gain' in names and not any(n.startswith('blocks.0.sh_') for n in names)
    assert getattr(m1.blocks[1], 'sharp', False) and not getattr(m1.blocks[0], 'sharp', False)


def test_gain_learns_and_read_is_causal():
    from platypus.model import Model
    torch.manual_seed(3); m = Model(_cfg(mix_query=True, mix_sharp_blocks=(0, 1), mix_sharp_window=16)); m.train()
    x = torch.randint(0, 256, (2, 40))
    m.features(x).pow(2).mean().backward()
    g = m.blocks[1].sh_gain.grad
    assert g is not None and float(g.abs().sum()) > 0                     # the zero gain receives a gradient: the read can be learned
    with torch.no_grad():
        for b in m.blocks: b.sh_gain.fill_(0.5)
    m.eval(); x2 = x.clone(); x2[:, 30:] = torch.randint(0, 256, (2, 10))
    with torch.no_grad(): f1 = m.features(x); f2 = m.features(x2)
    assert torch.allclose(f1[:, :30], f2[:, :30], atol=1e-5)              # causal
    assert not torch.allclose(f1[:, 30:], f2[:, 30:], atol=1e-3)


def test_window_bounds_the_read():
    """the sharp read at position t sees only positions t-W .. t-1: changing a byte more than W before t leaves it unchanged"""
    from platypus.layers import _local_attn
    torch.manual_seed(4); B, T, C, W = 1, 40, 8, 8
    k = torch.randn(B, T, C); v = torch.randn(B, T, C); q = torch.randn(B, T, C)
    sc = torch.full((1,), 2.0); rel = torch.zeros(1, W)
    o1 = _local_attn(k, v, 1, B, T, sc, rel, W, q=q)
    k2 = k.clone(); v2 = v.clone(); k2[:, 5] += 3.0; v2[:, 5] += 3.0
    o2 = _local_attn(k2, v2, 1, B, T, sc, rel, W, q=q)
    assert torch.allclose(o1[:, 5 + W + 1:], o2[:, 5 + W + 1:], atol=1e-6)
    assert not torch.allclose(o1[:, 6:5 + W + 1], o2[:, 6:5 + W + 1], atol=1e-4)


def test_trunk_binding_readout_reports_the_sharp_read(capsys):
    from platypus.model import Model
    from platypus.inference import trunk_vc as TV
    c = _cfg(mix_query=True, mix_sharp_blocks=(1,), mix_sharp_window=32); c.inf_trunk_ref_behave_n = 12
    torch.manual_seed(5); m = Model(c)
    TV.ref_bind_report(m, c, 0, 1)
    out = [l for l in capsys.readouterr().out.splitlines() if 'TRUNK BINDING' in l][0]
    b1, b2 = out.split('block 2:')
    assert 'sharp read flatness' in b2 and 'sharp read flatness' not in b1
    assert '(gain 0.00)' in b2
