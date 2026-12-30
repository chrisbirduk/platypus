"""kra90: learned latent composition readout (latcomp.py) on the trunk's codes of the distant records."""
import json
import os
import random
import zlib
import torch
from platypus.config import Config

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_defaults_and_preset():
    c = Config(); assert int(c.inf_lc) == 0 and int(c.inf_lc_docs) == 2000
    p = os.path.join(HERE, 'configs', 'presets', 'cg27a_kra90.overrides.json')
    if os.path.exists(p):
        d = json.load(open(p))
        d0 = json.load(open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89e.overrides.json')))
        diff = {k for k in set(d) | set(d0) if not k.startswith('_') and d.get(k) != d0.get(k)}
        assert diff == {'inf_lc', 'inf_lc_docs'}, diff
        env = open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra90_pass1.env')).read()
        assert 'LAB_OVR_FILE=configs/presets/cg27a_kra90.overrides.json' in env and env.startswith('# Preset: cg27a_kra90_pass1') and "'" not in env.split('\n')[0]


def test_readout_runs(monkeypatch, capsys, belief=0.0):
    import platypus.inference.premises as P
    import platypus.inference.kmem as K
    rs = random.Random(0); R = []; PRD = {}
    W = {'in': 'P131', 'of': 'P17', 'born in': 'P19', 'and': None}
    for di in range(400):                                                     # documents: town in region, region in country, person born in town
        t, r_, c, p = f"T{di}", f"R{di % 40}", f"C{di % 6}", f"P{di}"
        for (a, w, b) in ((t, 'in', r_), (r_, 'of', c), (p, 'born in', t), (t, 'and', p)):
            R.append((di, a, b, w, w.split()[-1], 1 + len(w.split()), True, ''))
            if W[w]: PRD.setdefault((a, b), set()).add(W[w])
        PRD.setdefault((t, c), set()).add('P17'); PRD.setdefault((p, r_), set()).add('P19r')
        R.append((di, t, c, ', in', 'in', 2, True, ''))
    monkeypatch.setattr(P, '_load_distant', lambda cfg: None); P._PM.update(R=R, ND=400, PRD=PRD)
    def fake_states(model, texts):
        v = torch.stack([torch.randn(16, generator=torch.Generator().manual_seed(zlib.crc32(t.strip().encode()) % 99991)) for t in texts])
        return v, v
    monkeypatch.setattr(K, '_km_prefix_states', fake_states)
    from platypus.inference.latcomp import lc_readout
    c = Config(); c.inf_lc = 1; c.inf_lc_steps = 200; c.inf_premises_visits = 1; c.inf_lc_docs = 400
    if belief: c.inf_lc_belief = belief; c.inf_lc_hidden = 16; c.inf_lc_dim = 8; c.inf_lc_few = 1; c.inf_lc_agree = 1
    m = torch.nn.Linear(1, 1)
    lc_readout(m, c, 1)
    out = capsys.readouterr().out
    assert '[LATENT COMPOSITION | visit 2]' in out, out
    assert 'skipped' in out or ('ORIGINAL first among candidates' in out and 'A+B HYBRID' in out and 'RENAMED' in out), out
    if belief and 'skipped' not in out: assert 'BELIEF GATE' in out and 'FEW-PAIR NAMING' in out, out


def test_readout_runs_belief_small_net(monkeypatch, capsys):
    test_readout_runs(monkeypatch, capsys, belief=0.8)


def test_kra90c_preset_and_label_free_paths():
    p = os.path.join(HERE, 'configs', 'presets', 'cg27a_kra90c.overrides.json')
    if os.path.exists(p):
        d = json.load(open(p))
        d0 = json.load(open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra90.overrides.json')))
        diff = {k for k in set(d) | set(d0) if not k.startswith('_') and d.get(k) != d0.get(k)}
        assert diff == {'inf_kmi_bytenames', 'inf_rchain_loc', 'inf_rti_typed', 'inf_reader_chunk'}, diff
        assert d['inf_rti_typed'] == 0 and d['inf_reader_chunk'] == 0 and d['inf_rchain_loc'] == 2 and d['inf_kmi_bytenames'] == 1
        env = open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra90c_pass1.env')).read()
        assert 'LAB_OVR_FILE=configs/presets/cg27a_kra90c.overrides.json' in env and env.startswith('# Preset: cg27a_kra90c_pass1') and "'" not in env.split('\n')[0]
    assert int(Config().inf_kmi_bytenames) == 0 and int(Config().inf_rchain_loc) == 1
    src = open(os.path.join(HERE, 'platypus', 'inference', 'realchain.py')).read()
    assert "loc == 2 and C_ not in HT" in src and "loc0 == 1 and" in src


def test_kra90c_byte_spans_replace_regex():
    import platypus.inference.kmem as K
    import platypus.inference.bytenames as B
    c = Config(); c.inf_kmi_bytenames = 1
    old = K._KMI_RUN
    try:
        B._BY['on'] = True; B._BY.pop('kmi', None)
        B.by_install(None, c)
        assert isinstance(K._KMI_RUN, B.ByName)
    finally:
        from platypus.common import _set_global
        _set_global('_KMI_RUN', old); K._KMI_RUN = old; B._BY.pop('kmi', None)


def test_kra90b_belief_gate_report(capsys):
    """kra90b: the threshold comes from the calibration half only; a perfectly separating margin answers the confident evaluation questions"""
    import numpy as np
    from platypus.inference.latcomp import _lc_belief_report
    rs = np.random.RandomState(0); n = 200; ok = rs.rand(n) < 0.5; m = np.where(ok, 1.0 + rs.rand(n), rs.rand(n))   # right answers have margin > 1
    res = {k: list(ok) for k in ('BRIDGES', 'B LEARNED', 'A+B HYBRID')}
    for k in ('BRIDGES', 'B LEARNED', 'A+B HYBRID'): res['_m_' + k] = list(m)
    res['_cal'] = list(np.arange(n) % 2 == 0)
    _lc_belief_report({False: res}, 1.0, 3, 0.16)                               # demand all right on calibration: the threshold lands above every wrong margin
    out = capsys.readouterr().out
    assert 'BELIEF GATE | visit 4' in out and 'right when answering 1.00' in out and 'WRONG 0.000 of all' in out, out


def test_kra96_agreement_gate_report(capsys):
    """kra96: the agreement gate answers only where the rule path agrees, and never with an infinite threshold"""
    import numpy as np
    from platypus.inference.latcomp import _lc_belief_report
    rs = np.random.RandomState(1); n = 200; ok = rs.rand(n) < 0.5; ag = ok | (rs.rand(n) < 0.1)   # agreement mostly where B is right
    m = rs.rand(n)                                                              # margin uninformative
    res = {k: list(ok) for k in ('BRIDGES', 'B LEARNED', 'A+B HYBRID')}
    for k in ('BRIDGES', 'B LEARNED', 'A+B HYBRID'): res['_m_' + k] = list(m)
    res['_cal'] = list(np.arange(n) % 2 == 0); res['_agA'] = list(ag)
    _lc_belief_report({False: res}, 0.8, 1, 0.16, agree=1)
    out = capsys.readouterr().out
    assert 'AGREEMENT | visit 2' in out and 'B, A AGREES: threshold' in out, out
    line = [l for l in out.splitlines() if 'BELIEF GATE' in l][0]
    seg = line.split('B, A AGREES:')[1]
    assert 'none reaches it' not in seg and 'threshold -inf' not in seg, seg
    assert float(seg.split('right when answering ')[1][:4]) >= 0.8, seg


def test_kra98_memory_helpers():
    """kra98: exact recall and read vs never-read from noisy queries; a rotation recovers keys stored in another basis"""
    from platypus.inference.latcomp import _mem_eval, _procrustes, _corrupt
    g = torch.Generator().manual_seed(0); K = torch.nn.functional.normalize(torch.randn(3000, 32, generator=g), dim=-1)
    rd = list(range(200)); Qr = torch.nn.functional.normalize(K[:200] + 0.05 * torch.randn(200, 32, generator=g), dim=-1)
    Qn = torch.nn.functional.normalize(torch.randn(200, 32, generator=g), dim=-1)
    res = _mem_eval(K, rd, Qr, Qn, sizes=(1000, 0))
    assert set(res) == {1000, 3000} and res[3000][0] > 0.95 and res[3000][1] > 0.95 and res[3000][2] < 0.05, res
    Q, _ = torch.linalg.qr(torch.randn(32, 32, generator=g)); R = _procrustes(K[:500] @ Q, K[:500])
    assert torch.allclose(K[600:700] @ Q @ R, K[600:700], atol=1e-4)
    t = 'the quick brown fox jumps'; assert _corrupt(t, 1) == _corrupt(t, 1) and len(_corrupt(t, 1)) < len(t)


def test_kra98_readout_runs(monkeypatch, capsys):
    """kra98: the readout with the instance objective and the memory runs (memory skipped on the toy's repeated texts)"""
    import platypus.inference.premises as P
    import platypus.inference.kmem as K
    monkeypatch.setattr(P, '_load_distant', lambda cfg: None)
    rs = random.Random(0); R = []; PRD = {}
    for di in range(800):
        t, r_, c, p = f"T{di}", f"R{di % 40}", f"C{di % 6}", f"P{di}"
        for (a, w, b) in ((t, f'lies within the region {di}', r_), (r_, 'of', c), (p, 'born in', t), (t, 'and', p), (t, 'in', c)):
            R.append((di, a, b, w, w.split()[-1], 1 + len(w.split()), True, ''))
        PRD.setdefault((t, r_), set()).add('P131'); PRD.setdefault((r_, c), set()).add('P17'); PRD.setdefault((p, t), set()).add('P19'); PRD.setdefault((t, c), set()).add('P17')
    P._PM.update(R=R, ND=800, PRD=PRD)
    def fake_states(model, texts):
        v = torch.stack([torch.randn(16, generator=torch.Generator().manual_seed(zlib.crc32(t.strip().encode()) % 99991)) for t in texts]); return v, v
    monkeypatch.setattr(K, '_km_prefix_states', fake_states)
    from platypus.inference.latcomp import lc_readout
    c = Config(); c.inf_lc = 1; c.inf_lc_steps = 60; c.inf_premises_visits = 1; c.inf_lc_docs = 800; c.inf_lc_inst = 1.0; c.inf_lc_mem = 1
    m = torch.nn.Linear(1, 1); lc_readout(m, c, 0); lc_readout(m, c, 1)
    out = capsys.readouterr().out
    assert 'LATENT MEMORY | visit 2' in out and 'Traceback' not in out and 'unavailable' not in out, out
    assert 'exact @1' in out and 'LATENT MEMORY, ACROSS VISITS | visit 2' in out, out
