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
    d = json.load(open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra90.overrides.json')))
    d0 = json.load(open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89e.overrides.json')))
    diff = {k for k in set(d) | set(d0) if not k.startswith('_') and d.get(k) != d0.get(k)}
    assert diff == {'inf_lc', 'inf_lc_docs'}, diff
    env = open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra90_pass1.env')).read()
    assert 'LAB_OVR_FILE=configs/presets/cg27a_kra90.overrides.json' in env and env.startswith('# Preset: cg27a_kra90_pass1') and "'" not in env.split('\n')[0]


def test_readout_runs(monkeypatch, capsys):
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
    m = torch.nn.Linear(1, 1)
    lc_readout(m, c, 1)
    out = capsys.readouterr().out
    assert '[LATENT COMPOSITION | visit 2]' in out, out
    assert 'skipped' in out or ('ORIGINAL first among candidates' in out and 'A+B HYBRID' in out and 'RENAMED' in out), out
