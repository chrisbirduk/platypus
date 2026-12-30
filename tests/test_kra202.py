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


def test_two_hop_funnel_readout(capsys):
    """kra202 TWO-HOP FUNNEL: unfound probe chains counted by the first stage lost (reading, recording, pairing, proposing)."""
    from platypus.inference import audit
    from platypus.inference.store import _INFM
    from platypus.inference.probes import _INF
    sents = [b'Alpo met Bexo.', b'Bexo met Cyro.', b'Dumo met Exo.', b'Gaxo met Hivo.', b'Hivo met Ilo.']
    idx = {}
    for i, s in enumerate(sents):
        for n in s.rstrip(b'.').split(b' met '): idx.setdefault(n, []).append(i)
    S = dict(conc=[], idx=idx, it=[dict(s=s) for s in sents], df={},
             facts=[dict(A='Alpo', B='Bexo'), dict(A='Gaxo', B='Hivo'), dict(A='Hivo', B='Ilo')], pairs=set())
    probes = [dict(names=['Alpo', 'Bexo', 'Cyro']), dict(names=['Dumo', 'Exo', 'Fyo']), dict(names=['Gaxo', 'Hivo', 'Ilo']), dict(names=['Jo', 'Ko', 'Lo'])]
    cr = [[False, 0.1, None, False, p['names'][0], 'X', p['names'][2]] for p in probes]
    old = (_INFM.get('gap_dbg'), _INF.get('probes'))
    _INFM['gap_dbg'] = True; _INF['probes'] = probes
    try: audit._inf_abstain_sources(S, cr, 'test')
    finally: _INFM['gap_dbg'], _INF['probes'] = old
    out = [l for l in capsys.readouterr().out.splitlines() if 'TWO-HOP FUNNEL' in l][0]
    assert '4 unfound probe chains' in out and 'first link never read (no sentence with both names) 1' in out
    assert 'second link never read 1' in out and 'second link not recorded as a fact 1' in out and 'pair never tried 1' in out


def test_gru_backward_in_eval_mode():
    """GPU kra202 seed 5: cuDNN refused an RNN backward with the model in eval mode (the wake distillation step); the GRU now always
    runs in training mode (no dropout, so the output is the same)."""
    torch.manual_seed(3); m = PreRec(16, 'gru'); h = torch.randn(2, 20, 16)
    with torch.no_grad(): m.out.weight.normal_(0, 0.1)
    m.train(); o_tr = m(h).detach(); m.eval(); o_ev = m(h)
    assert torch.allclose(o_tr, o_ev) and m.rnn.training
    o_ev.pow(2).sum().backward(); assert m.rnn.weight_hh_l0.grad is not None


@pytest.mark.parametrize('kind', ['gru', 'scan'])
def test_step_matches_forward_and_teacher_sampler_state(kind):
    """kra202: the recurrent samplers embed one byte at a time; the layer's step must equal its forward over the sequence, advance once
    per byte, and give a second role at the same byte the same output (blended strands)."""
    from platypus.model import Model
    from platypus.sampler import Teachers
    torch.manual_seed(4); m = PreRec(16, kind)
    with torch.no_grad(): m.out.weight.normal_(0, 0.2)
    e = torch.randn(3, 12, 16); full = m(e); st = None; outs = []
    for t in range(12): o, st = m.step(e[:, t:t + 1], st); outs.append(o)
    assert torch.allclose(torch.cat(outs, 1), full, atol=1e-5)
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.pre_rec = kind
    torch.manual_seed(5); M = Model(c); M.eval()
    with torch.no_grad(): M.pre_rec.out.weight.normal_(0, 0.2)
    TT = Teachers.__new__(Teachers); TT.model = M; TT.cfg = c; TT.emb = None
    x = torch.randint(0, 256, (2, 10)); base, got = [], []
    with torch.no_grad():
        for t in range(10):
            e0 = TT._emb_tok0(x[:, t:t + 1], t, 'main'); base.append(e0)
            g1 = TT._emb_tok(x[:, t:t + 1], t, 'main'); g2 = TT._emb_tok(x[:, t:t + 1], t, 'lvl1')   # second role, same byte
            assert torch.allclose(g1, g2); got.append(g1)
        ref = torch.cat(base, 1); ref = ref + M.pre_rec(ref)
    assert torch.allclose(torch.cat(got, 1), ref, atol=1e-5)
