"""kra202: recurrent query context (pre_rec) - a recurrent layer between the byte embedding and the first delta-rule block."""
import platypus  # noqa: F401
import pytest
import torch
from platypus.config import Config
from platypus.prerec import PreRec, gated_scan


def test_off_by_default():
    assert Config().pre_rec == ''


def test_scan_matches_sequential():
    torch.manual_seed(0); a = torch.rand(2, 50, 8) * 0.95 + 0.05; u = torch.randn(2, 50, 8)
    S = torch.zeros(2, 8); ref = []
    for t in range(50): S = a[:, t] * S + (1 - a[:, t]) * u[:, t]; ref.append(S)
    assert torch.allclose(gated_scan(a, u), torch.stack(ref, 1), atol=1e-5)


@pytest.mark.parametrize('kind', ['gru', 'scan'])
def test_zero_at_init_causal_and_learns(kind):
    torch.manual_seed(1); m = PreRec(16, kind); h = torch.randn(2, 40, 16)
    assert float(m(h).detach().abs().max()) == 0.0                      # starts as a no-op
    with torch.no_grad(): m.out.weight.normal_(0, 0.1)
    h2 = h.clone(); h2[:, 25:] += torch.randn(2, 15, 16)
    with torch.no_grad(): o1 = m(h); o2 = m(h2)
    assert torch.allclose(o1[:, :25], o2[:, :25], atol=1e-5)    # causal
    m(h).pow(2).sum().backward()
    inner = m.rnn.weight_ih_l0 if kind == 'gru' else m.wu.weight
    assert inner.grad is not None and float(inner.grad.abs().sum()) > 0


@pytest.mark.parametrize('kind', ['gru', 'scan'])
def test_trunk_unchanged_at_init(kind):
    from platypus.model import Model
    c0 = Config(); c1 = Config(); c1.pre_rec = kind
    for c in (c0, c1): c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024
    torch.manual_seed(2); m0 = Model(c0); torch.manual_seed(2); m1 = Model(c1)
    m1.load_state_dict(m0.state_dict(), strict=False); m0.eval(); m1.eval()
    x = torch.randint(0, 256, (2, 48))
    with torch.no_grad(): assert torch.allclose(m0.features(x), m1.features(x), atol=1e-5)
    assert any(n.startswith('pre_rec.') for n, _ in m1.named_parameters())
