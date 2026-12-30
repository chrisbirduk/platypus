"""kra89: belief traces (written composites consolidated in the latent operators, not taught to the trunk) and the system answer path."""
import json
import os
import torch
import torch.nn.functional as F
from platypus.config import Config
import platypus.inference.kmem as K

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_defaults_off():
    c = Config()
    assert int(c.inf_belief_traces) == 0 and int(c.inf_belief_notrunk) == 0 and int(c.inf_belief_answer) == 0
    assert float(c.inf_belief_tau) == 0.3 and float(c.inf_belief_neg) == 0.6 and float(c.inf_belief_fly_q) == 0.75


def test_preset():
    p = os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89.overrides.json')
    if not os.path.exists(p): return
    d = json.load(open(p))
    d88 = json.load(open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra88.overrides.json')))
    assert d['inf_belief_traces'] == 1 and d['inf_belief_notrunk'] == 1 and d['inf_belief_answer'] == 1
    diff = {k for k in set(d) | set(d88) if not k.startswith('_') and d.get(k) != d88.get(k)}
    assert diff == {'inf_belief_traces', 'inf_belief_notrunk', 'inf_belief_answer'}, diff
    env = open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89_pass1.env')).read()
    assert 'LAB_OVR_FILE=configs/presets/cg27a_kra89.overrides.json' in env and env.startswith('# Preset: cg27a_kra89_pass1')
    assert "'" not in env.split('\n')[0]


def _world():
    torch.manual_seed(0)
    ph = {'parent': 'is a child of', 'grand': 'is a grandchild of', 'mgr': 'reports to', 'skip': 'reports via'}
    roots = ['R%d' % i for i in range(4)]; mids = ['M%d' % i for i in range(8)]; leaves = ['L%d' % i for i in range(16)]
    par = {m: roots[i // 2] for i, m in enumerate(mids)}; par.update({l: mids[i // 2] for i, l in enumerate(leaves)})
    W = {'parent': par, 'mgr': {}, 'moves': {}, 'planted': [(0, '', 'grand', l, par[par[l]]) for l in leaves[:10]]}
    names = roots + mids + leaves; NI = {n: i for i, n in enumerate(names)}; DN = sorted(roots + mids); DP = {n: i for i, n in enumerate(DN)}
    Z = F.normalize(torch.randn(len(names), 16), dim=-1); DI = torch.tensor([NI[n] for n in DN])
    OP = {ph['parent']: torch.randn(16, 16), ph['grand']: torch.randn(16, 16)}
    rules = {ph['grand']: (ph['parent'], ph['parent'])}
    m = torch.nn.Linear(1, 1)
    m.__dict__['_ra_written'] = {(ph['grand'], l, par[par[l]]): 1 for l in leaves[10:13]}
    m.__dict__['_ra_written'][(ph['grand'], leaves[13], roots[0] if par[par[leaves[13]]] != roots[0] else roots[1])] = 1
    m.__dict__['_rj_retr'] = {(ph['grand'], leaves[14], roots[2]): 1}
    tg = [(0, l, ph['grand'], par[par[l]]) for l in leaves[10:16]]
    tuJ = [(1, 'N%d' % i, ph['grand'], 'X%d' % i) for i in range(3)]   # never-read: answers are not recorded names
    for n in ('N0', 'N1', 'N2'):
        NI[n] = len(NI)
    Z = torch.cat([Z, F.normalize(torch.randn(3, 16), dim=-1)])
    REC = {(l, ph['grand']): par[par[l]] for l in leaves[:10]}
    return m, W, ph, rules, OP, Z, NI, DI, DN, DP, tg, tuJ, REC


def test_belief_readout_covers_never_read(capsys):
    m, W, ph, rules, OP, Z, NI, DI, DN, DP, tg, tuJ, REC = _world()
    c = Config(); c.inf_kmc_rulej_belief = 1
    K._belief_readout(m, c, 2, W, ph, {0}, rules, OP, lambda O, v: v @ O, Z, NI, DI, DN, DP, tg, tuJ)
    out = capsys.readouterr().out
    assert 'NEVER-READ families n 3' in out, out


def test_answer_path(capsys):
    m, W, ph, rules, OP, Z, NI, DI, DN, DP, tg, tuJ, REC = _world()
    c = Config(); c.inf_belief_answer = 1
    K._belief_answer(m, c, 2, W, ph, {0}, rules, OP, lambda O, v: v @ O, Z, NI, DI, DN, DP, tg, tuJ, REC)
    out = capsys.readouterr().out
    assert '[SYSTEM ANSWER PATH | visit 3] kra89' in out and 'unavailable' not in out, out
    rd = [l for l in out.split('\n') if 'READ (planted composites) n 10' in l][0]
    assert 'ON RECORD 1.00 (right 1.00)' in rd, rd                      # read keys come from the provenance index
    for g in ('WRITTEN, right', 'WRITTEN, WRONG', 'HELD BACK', 'RETRACTED', 'NEVER-READ'):
        ln = [l for l in out.split('\n') if g in l and 'SYSTEM ANSWER PATH' in l and ' n ' in l]
        assert ln and 'ON RECORD 0.00' in ln[0], (g, ln)                  # never on record without the key
    assert 'FALSE MEMORY 0.00' in [l for l in out.split('\n') if 'WRITTEN, WRONG' in l][0]


def test_belief_hinge_fit():
    """the belief hinge as used in route J's fit: beliefs settle near tau, read facts near 0, negatives above neg"""
    torch.manual_seed(1)
    D = 16; N = 60; Z = F.normalize(torch.randn(N, D), dim=-1)
    read = [(i, (i * 7) % N) for i in range(0, 30)]; bel = [(i, (i * 7) % N) for i in range(30, 45)]; neg = [(i, (i * 11) % N) for i in range(45, 55)]
    net = torch.nn.Sequential(torch.nn.Linear(D, 256), torch.nn.GELU(), torch.nn.Linear(256, D)); o = torch.optim.Adam(net.parameters(), lr=1e-3)
    A = torch.tensor([a for a, b in read]); B = torch.tensor([b for a, b in read]); bA = torch.tensor([a for a, b in bel]); bC = torch.tensor([b for a, b in bel])
    nA = torch.tensor([a for a, b in neg]); nC = torch.tensor([b for a, b in neg])
    E = lambda a, c: 1 - (F.normalize(net(Z[a]), dim=-1) * Z[c]).sum(-1)
    for _ in range(1500):
        l = E(A, B).mean() + F.relu(E(bA, bC) - 0.3).mean() + 0.5 * F.relu(0.6 - E(nA, nC)).mean(); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad():
        er, eb, en = float(E(A, B).mean()), float(E(bA, bC).mean()), float(E(nA, nC).min())
    assert er < 0.1 and 0.2 < eb < 0.35 and en >= 0.55, (er, eb, en)


def test_kra89b_preset_and_answer_fixes(capsys):
    p = os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89b.overrides.json')
    if os.path.exists(p):
        d = json.load(open(p))
        d89 = json.load(open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89.overrides.json')))
        diff = {k for k in set(d) | set(d89) if not k.startswith('_') and d.get(k) != d89.get(k)}
        assert diff == {'inf_belief_fly_prec', 'inf_belief_rec_read'}, diff
        env = open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89b_pass1.env')).read()
        assert 'LAB_OVR_FILE=configs/presets/cg27a_kra89b.overrides.json' in env and env.startswith('# Preset: cg27a_kra89b_pass1') and "'" not in env.split('\n')[0]
    c = Config(); assert float(c.inf_belief_fly_prec) == 0.0 and int(c.inf_belief_rec_read) == 0
    m, W, ph, rules, OP, Z, NI, DI, DN, DP, tg, tuJ, REC = _world()
    c.inf_belief_answer = 1; c.inf_belief_fly_prec = 0.99
    K._belief_answer(m, c, 2, W, ph, {0}, rules, OP, lambda O, v: v @ O, Z, NI, DI, DN, DP, tg, tuJ, REC, 4)
    out = capsys.readouterr().out
    assert 'calibrated on 10 recorded composite keys' in out and '4 composite keys from the text read' in out and 'unavailable' not in out, out
    nv = [l for l in out.split('\n') if 'NEVER-READ' in l and ' n ' in l][0]
    assert 'ON RECORD 0.00' in nv, nv


def test_kra89c_preset_and_provenance(capsys):
    p = os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89c.overrides.json')
    if os.path.exists(p):
        d = json.load(open(p))
        d89 = json.load(open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89b.overrides.json')))
        diff = {k for k in set(d) | set(d89) if not k.startswith('_') and d.get(k) != d89.get(k)}
        assert diff == {'inf_belief_read_ex'}, diff
        env = open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89c_pass1.env')).read()
        assert 'LAB_OVR_FILE=configs/presets/cg27a_kra89c.overrides.json' in env and env.startswith('# Preset: cg27a_kra89c_pass1') and "'" not in env.split('\n')[0]
    assert int(Config().inf_belief_read_ex) == 0
    m, W, ph, rules, OP, Z, NI, DI, DN, DP, tg, tuJ, REC = _world()
    # a written key that was also READ in the text is on record but is NOT a provenance error
    l = [k for k in m.__dict__['_ra_written']][0][1]; par = W['parent']
    W['planted'].append((0, '', 'grand', l, par[par[l]])); REC[(l, ph['grand'])] = par[par[l]]
    c = Config(); c.inf_belief_answer = 1
    K._belief_answer(m, c, 2, W, ph, {0}, rules, OP, lambda O, v: v @ O, Z, NI, DI, DN, DP, tg, tuJ, REC)
    out = capsys.readouterr().out
    wr = [x for x in out.split('\n') if 'WRITTEN, right n' in x][0]
    assert 'ON RECORD 0.33' in wr and 'PROVENANCE ERROR (unread key on record) 0.00' in wr, wr


def test_kra89d_preset_and_null_cap(capsys):
    p = os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89d.overrides.json')
    if os.path.exists(p):
        d = json.load(open(p))
        d89 = json.load(open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89c.overrides.json')))
        diff = {k for k in set(d) | set(d89) if not k.startswith('_') and d.get(k) != d89.get(k)}
        assert diff == {'inf_belief_null_q'}, diff
        env = open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89d_pass1.env')).read()
        assert 'LAB_OVR_FILE=configs/presets/cg27a_kra89d.overrides.json' in env and env.startswith('# Preset: cg27a_kra89d_pass1') and "'" not in env.split('\n')[0]
    assert float(Config().inf_belief_null_q) == 0.0
    m, W, ph, rules, OP, Z, NI, DI, DN, DP, tg, tuJ, REC = _world()
    for i, mid in enumerate(['M%d' % j for j in range(8)]):
        m.__dict__['_ra_written'][(ph['grand'], mid, 'R0')] = 1
    for j in range(20):
        NI['F%d' % j] = len(NI)
    Z = torch.cat([Z, F.normalize(torch.randn(20, 16), dim=-1)])
    c = Config(); c.inf_belief_answer = 1; c.inf_belief_null_q = 0.05
    K._belief_answer(m, c, 2, W, ph, {0}, rules, OP, lambda O, v: v @ O, Z, NI, DI, DN, DP, tg, tuJ, REC)
    out = capsys.readouterr().out
    assert 'subjects with no record or belief' in out and 'unavailable' not in out, out


def test_kra89e_preset_and_null_negatives():
    p = os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89e.overrides.json')
    if os.path.exists(p):
        d = json.load(open(p))
        d89 = json.load(open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89d.overrides.json')))
        diff = {k for k in set(d) | set(d89) if not k.startswith('_') and d.get(k) != d89.get(k)}
        assert diff == {'inf_belief_null_neg'}, diff
        env = open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra89e_pass1.env')).read()
        assert 'LAB_OVR_FILE=configs/presets/cg27a_kra89e.overrides.json' in env and env.startswith('# Preset: cg27a_kra89e_pass1') and "'" not in env.split('\n')[0]
    assert int(Config().inf_belief_null_neg) == 0
    src = open(os.path.join(HERE, 'platypus', 'inference', 'kmem.py')).read()
    assert 'fit(rd8, bel=bl, neg=ng, nul=nu8)' in src and 'a not in tst8' in src
    # the null hinge as used in route J's fit: beliefs stay near tau while unknown subjects' BEST energy rises above neg,
    # and unknown subjects never trained on (the evaluation's) follow
    torch.manual_seed(2)
    D = 16; N = 120; Z = F.normalize(torch.randn(N, D), dim=-1); DI = torch.arange(0, 20)
    read = [(i, i % 20) for i in range(20, 50)]; bel = [(i, (i * 3) % 20) for i in range(50, 65)]
    nul = list(range(65, 105)); held = list(range(105, 120))
    net = torch.nn.Sequential(torch.nn.Linear(D, 256), torch.nn.GELU(), torch.nn.Linear(256, D)); o = torch.optim.Adam(net.parameters(), lr=1e-3)
    A = torch.tensor([a for a, b in read]); B = torch.tensor([b for a, b in read]); bA = torch.tensor([a for a, b in bel]); bC = torch.tensor([b for a, b in bel]); uA = torch.tensor(nul)
    E = lambda a, c: 1 - (F.normalize(net(Z[a]), dim=-1) * Z[DI][c]).sum(-1)
    best = lambda a: 1 - (F.normalize(net(Z[a]), dim=-1) @ Z[DI].t()).max(-1).values
    for _ in range(1500):
        l = (E(A, B)).mean() + F.relu(E(bA, bC) - 0.3).mean() + 0.5 * F.relu(0.6 - best(uA)).mean(); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad():
        eb, eu, eh = float(E(bA, bC).max()), float(best(uA).min()), float(best(torch.tensor(held)).median())
    assert eb < 0.35 and eu > 0.5 and eh > eb, (eb, eu, eh)
