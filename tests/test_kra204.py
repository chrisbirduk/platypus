"""kra204: low-rank private n-gram tables (ngp_rank)."""
import platypus  # noqa: F401
import torch
from platypus.config import Config


def _model(rank):
    from platypus.model import Model
    from platypus.private import ngp_init
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.ngp = (2, 3); c.ngp_rows = 512; c.ngp_rank = rank
    torch.manual_seed(0); m = Model(c); ngp_init(m, c); return m, c


def test_default_full_width():
    assert Config().ngp_rank == 0
    m, c = _model(0)
    assert m.__dict__['_ngp_P'] is None and m.__dict__['_ngp_popt'] is None and m.__dict__['_ngp'][0][0].embedding_dim == 64


def test_low_rank_tables_project_to_model_width_and_learn():
    from platypus.private import ngp_vec
    from platypus.slots import _ngp_step_0
    m, c = _model(4)
    E = m.__dict__['_ngp'][1][0]; P = m.__dict__['_ngp_P'][1]
    assert E.embedding_dim == 4 and tuple(P.weight.shape) == (64, 4)
    x = torch.randint(0, 256, (2, 20)); v = ngp_vec(m, x, 1)
    assert tuple(v.shape) == (2, 20, 64) and float(v.abs().max()) == 0.0            # rows start at zero: a no-op
    (ngp_vec(m, x, 1) * torch.randn(2, 20, 64)).sum().backward()
    assert E.weight.grad is not None
    _ngp_step_0(m, c, 1e-3)
    assert float(E.weight.abs().sum()) > 0                                          # the table learned
    (ngp_vec(m, x, 1) * torch.randn(2, 20, 64)).sum().backward(); _ngp_step_0(m, c, 1e-3)
    w0 = P.weight.detach().clone(); (ngp_vec(m, x, 1) * torch.randn(2, 20, 64)).sum().backward(); _ngp_step_0(m, c, 1e-3)
    assert not torch.allclose(w0, P.weight)                                        # the projection learned
    params = sum(p.numel() for d in m.__dict__['_ngp'] for E_ in m.__dict__['_ngp'][d] for p in [E_.weight]) + sum(m.__dict__['_ngp_P'][d].weight.numel() for d in m.__dict__['_ngp_P'])
    full = sum(E_.weight.numel() for d in _model(0)[0].__dict__['_ngp'] for E_ in _model(0)[0].__dict__['_ngp'][d])
    assert params * 10 < full


def test_time_readout_ages_held_conclusions_and_confirmations():
    """kra205: a conclusion held at visit 2 and confirmed by a second read at visit 4 is reported as confirmed at age 2."""
    from types import SimpleNamespace
    from platypus.inference.consgate import cons_gate
    it, rel = [], {}
    def add(s, w):
        i = len(it); it.append(dict(s=s.encode(), k='real', d=0, w=w)); ws = s.rstrip('.').split(' ')
        rel.setdefault((ws[0].encode(), ' '.join(ws[1:-1]).encode()), {}).setdefault(ws[-1].encode(), []).append(i); return i
    a = [add('Xavo is a child of Yuli.', 1), add('Xavo is a child of Yuli.', 2)]; b = add('Yuli is a child of Zeno.', 3)
    S = dict(it=it, rel=rel, idx={}, conc=[]); c = dict(A='Xavo', C='Zeno', src=(a[0], b)); cfg = SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2)
    out, msg = cons_gate(cfg, S, [c], {('Xavo', 'Zeno')}, 2)
    assert out == [] and 'held now 1 [age 0: 1 (1.00)]' in msg
    out, msg = cons_gate(cfg, S, [c], {('Xavo', 'Zeno')}, 3)
    assert 'held now 1 [age 1: 1 (1.00)]' in msg
    add('Yuli is a child of Zeno.', 9)                                             # the second read arrives
    out, msg = cons_gate(cfg, S, [c], {('Xavo', 'Zeno')}, 4)
    assert len(out) == 1 and 'confirmed this sleep after being held 1 [age 2: 1 (1.00)]' in msg and 'all confirmations so far 1' in msg and 'hf' not in c


def test_episode_age_readout():
    from platypus.inference import epimem as E
    E._EPI.pop('use', None); E._EPI.pop('usegap', None)
    E._epi_use([b'a', b'b', None], 1); E._epi_use([b'a'], 3)                      # a recalled at visit 1, then again 2 visits later
    r = E._epi_age_readout([b'a', b'b', b'c'], 3, 3)
    assert 'kept sentences 3' in r and '0: 1 (33%)' in r and '2: 1 (33%)' in r and 'never: 1 (33%)' in r
    assert 'last wake recalls 3' in r and 'first: 2' in r and 'K=2: 33.3%' in r and 'K=3: 0.0%' in r
    assert 'usegap' not in E._EPI


def test_trunk_binding_readout(capsys):
    """kra205: the trunk binding readout runs on a small model with a separate query and reports every mixer"""
    from platypus.model import Model
    from platypus.inference.trunk_vc import ref_bind_report
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.mix_query = True; c.mix_heads = 2; c.mix_conv = 4; c.inf_trunk_ref_behave_n = 6; c.inf_trunk_bind = 1; c.ngram_emb = (2, 3); c.ngram_size = 1024
    torch.manual_seed(0); m = Model(c)
    acc = ref_bind_report(m, c, 0, 1); out = capsys.readouterr().out
    assert '[TRUNK BINDING | visit 1]' in out and 'block 1:' in out and 'routing name' in out
    assert any(k[1] == 'name' and 'rt' in v and len(v['ks']) > 0 for k, v in acc.items()) and any(k[1] == 'pronoun' and 'pb' in v for k, v in acc.items())
    from platypus.layers import _KQV
    assert _KQV['on'] is False and _KQV['out'] == []


def test_mquake_fetch_retries_and_never_leaves_a_partial_file(tmp_path, monkeypatch):
    """31 Dec: a connection reset on the first attempts must not kill the run, and the cache is written only when complete"""
    import io, json as J, urllib.request
    from platypus.inference import mquake as MQ
    calls = {'n': 0}
    class R(io.BytesIO):
        def __enter__(s): return s
        def __exit__(s, *a): return False
    def fake(url, timeout=None):
        calls['n'] += 1
        if calls['n'] < 3: raise ConnectionResetError(104, 'Connection reset by peer')
        return R(J.dumps([{'case_id': 1}]).encode())
    monkeypatch.setattr(urllib.request, 'urlopen', fake); monkeypatch.setattr('time.sleep', lambda s: None)
    p = tmp_path / 'c' / 'MQuAKE-CF-3k-v2.json'; MQ._fetch(str(p))
    assert calls['n'] == 3 and J.load(open(p)) == [{'case_id': 1}] and not (tmp_path / 'c' / 'MQuAKE-CF-3k-v2.json.part').exists()
