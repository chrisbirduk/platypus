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
    au = [l for l in capsys.readouterr().out.splitlines() if 'EXTRACTION AUDIT' in l]
    S['fpend'] = {('Bexo', 'met', 'Cyro'): 1}; _INFM['gap_dbg'] = True; _INF['probes'] = probes
    try: audit._inf_abstain_sources(S, cr, 'test')
    finally: _INFM['gap_dbg'], _INF['probes'] = old
    au = [l for l in capsys.readouterr().out.splitlines() if 'EXTRACTION AUDIT' in l][0]
    assert '1 links read but never recorded' in au and 'triple found, below the repeat count 1' in au and "read 1 time(s)" in au


def _mdl_model():
    class M(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.film_codes = torch.nn.Parameter(torch.ones(3, 4)); s.__dict__['_ngp'] = {k: [torch.nn.Embedding(1000, 8)] for k in range(3)}
    m = M()
    for k in range(3): torch.nn.init.ones_(m.__dict__['_ngp'][k][0].weight)
    return m


def _mdl_run(mode):
    """slot 1 (old): the FiLM code helps by 0.05 bits/byte, the private n-grams by 0.001 (8000 parameters): over 1e6 bytes the FiLM code
    pays (5e4 bits against 40 BIC bits), the n-grams do not (1e3 bits against 8e4 BIC bits)."""
    import io
    from contextlib import redirect_stdout
    from types import SimpleNamespace
    from platypus.inference import residual as Rz, store as St
    m = _mdl_model(); m.__dict__['_mdl_nbytes'] = {1: 10 ** 6}
    def fake_bpc(model, get, sl, n=15, skip=0):
        f = bool(model.film_codes[sl].abs().sum() > 0); g = not isinstance(model.__dict__['_ngp'][sl][0], Rz._ZeroEmb) and float(model.__dict__['_ngp'][sl][0].weight.abs().sum()) > 0
        return 2.0 - 0.05 * f - 0.001 * g
    cfg = SimpleNamespace(inf_grad_harm_m=0.01, brake_eval_skip=15, inf_grad_harm_n=8, inf_grad_harm_mdl=mode, steps_per_task=10, batch_size=2, seq_len=4)
    b0 = St.bpc; St.bpc = fake_bpc; out = io.StringIO()
    try:
        with redirect_stdout(out): Rz.grad_harm(m, cfg, {0: None, 1: None, 2: None}, [0, 1, 2], lambda d: d, 2, 'visit 3')
    finally: St.bpc = b0
    return m, out.getvalue()


def test_mdl_reset_readout_and_decision():
    assert Config().inf_grad_harm_mdl == 0
    m, v = _mdl_run(1)                                                          # readout: nothing reset (the margin rule keeps helpful parts)
    assert 'MDL RESET' in v and 'FiLM code: 4 parameters' in v and 'PAYS' in v and 'does not pay' in v
    assert float(m.__dict__['_ngp'][1][0].weight.abs().sum()) > 0 and bool((m.film_codes[1] == 1).all())
    assert m.__dict__['_mdl_nbytes'][2] == 80                                   # the domain just read: + steps x batch x length
    m, v = _mdl_run(2)                                                          # MDL decides: the n-grams do not pay and are reset, the FiLM code stays
    assert float(m.__dict__['_ngp'][1][0].weight.abs().sum()) == 0 and bool((m.film_codes[1] == 1).all())
    assert "MDL resets {'0 ngram': 1, '1 ngram': 1}" in v or "'1 ngram': 1" in v


def test_transitive_support_rescues_grounded_chains_only():
    """kra203: a premise that is the model's own note counts through the read premises of the conclusion it records."""
    from types import SimpleNamespace
    from platypus.inference.consgate import cons_gate
    it, rel = [], {}
    def add(s, k='real'):
        i = len(it); it.append(dict(s=s.encode(), k=k, d=0))
        if k != 'inf':
            w = s.rstrip('.').split(' '); rel.setdefault((w[0].encode(), ' '.join(w[1:-1]).encode()), {}).setdefault(w[-1].encode(), []).append(i)
        return i
    p = [add('Xavo is a child of Yuli.') for _ in range(2)]; q = [add('Yuli is a child of Zeno.') for _ in range(2)]
    r = [add('Zeno is a child of Wira.') for _ in range(2)]; weak = add('Yuli is a child of Moro.'); s2 = [add('Moro is a child of Pell.') for _ in range(2)]
    c1 = dict(A='Xavo', C='Zeno', src=(p[0], q[0])); n1 = add('So Xavo is connected to Zeno.', k='inf')        # grounded note
    c3 = dict(A='Xavo', C='Moro', src=(p[0], weak)); n3 = add('So Xavo is connected to Moro.', k='inf')        # note grounded on a premise read once
    S = dict(it=it, rel=rel, idx={}, conc=[c1, c3])
    c2 = dict(A='Xavo', C='Wira', src=(n1, r[0])); c4 = dict(A='Xavo', C='Pell', src=(n3, s2[0]))
    truth = {('Xavo', 'Wira')}
    out, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2), S, [c2, c4], truth)                 # transitive off: both held
    assert out == [] and 'TRANSITIVE (kra203, readout)' in msg and 'would hold back 1 (0.00)' in msg
    out, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2, inf_cons_gate_transitive=1), S, [c2, c4], truth)
    assert [(c['A'], c['C']) for c in out] == [('Xavo', 'Wira')] and 'RESCUED by it 1 (probe-true 1.00)' in msg and '{' not in msg
    assert Config().inf_cons_gate_transitive == 0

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


def test_document_evidence_counts_distinct_windows():
    """kra203: a premise read twice in ONE window is one document; read in two windows, two (the replay gate's DOCUMENTS readout)."""
    from types import SimpleNamespace
    from platypus.inference.consgate import cons_gate, _docs
    it, rel = [], {}
    def add(s, w):
        i = len(it); it.append(dict(s=s.encode(), k='real', d=0, w=w)); ws = s.rstrip('.').split(' ')
        rel.setdefault((ws[0].encode(), ' '.join(ws[1:-1]).encode()), {}).setdefault(ws[-1].encode(), []).append(i); return i
    a = [add('Xavo is a child of Yuli.', 7), add('Xavo is a child of Yuli.', 7)]          # one window
    b = [add('Yuli is a child of Zeno.', 1), add('Yuli is a child of Zeno.', 2)]          # two windows
    S = dict(it=it, rel=rel, idx={}, conc=[])
    assert _docs(S, a[0], {}) == 1 and _docs(S, b[0], {}) == 2
    c = dict(A='Xavo', C='Zeno', src=(a[0], b[0]))
    out, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2), S, [c], {('Xavo', 'Zeno')})
    assert len(out) == 1 and 'DOCUMENTS (kra203 readout): both premises read in >= 2 distinct windows 0' in msg and 'otherwise 1 (probe-true 1.00)' in msg


def test_store_add_still_marks_new_sentences():
    """kra203 regression (GPU seed 5): a comment added to the store line swallowed "S_['new'].append(i_)", so no sentence was ever new:
    no facts, no links, no conclusions. Every stored sentence must still be queued as new, in code, not in a comment."""
    import os
    src = open(os.path.join(os.path.dirname(__file__), '..', 'platypus', 'inference', 'sentences.py')).read()
    lines = [l for l in src.splitlines() if "S_['it'].append({'s':s_" in l]
    assert lines and all("S_['new'].append(i_)" in l.split('#')[0] for l in lines)


def test_store_add_end_to_end_queues_new_and_window():
    """the store writer on a tiny trunk: every stored sentence is queued as new and keeps its window"""
    from platypus.model import Model
    from platypus.inference import sentences as SN
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024
    m = Model(c); txt = b'. Salqui works with Ulzogal. Ulzogal lives near Dutarzo. Nothing else happened here today. '
    X = torch.tensor([list((txt * 3)[:129])] * 2)
    SN.inf_store_add(m, c, X, 0); S = SN._inf_store(m)
    assert len(S['it']) > 0 and len(S['new']) == len(S['it']) and {it['w'] for it in S['it']} == {1, 2}
