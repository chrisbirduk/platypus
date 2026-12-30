"""kra88: the belief-in-the-latent-traces readout (route J's direct and derived energies; on record / probably / no answer)."""
import json
import os
import torch
import torch.nn.functional as F
from platypus.config import Config
import platypus.inference.kmem as K

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_default_off():
    assert int(Config().inf_kmc_rulej_belief) == 0 and int(Config().inf_kmc_rulej_stepwins) == 0


def test_preset():
    p = os.path.join(HERE, 'configs', 'presets', 'cg27a_kra88.overrides.json')
    if not os.path.exists(p): return
    with open(p, encoding='utf-8') as f: d = json.load(f)
    assert d['inf_kmc_rulej_belief'] == 1 and d['inf_rti_hedge'] == 0 and d['inf_rti_hedge_ul'] == 0 and d['inf_rti_ctl'] == 1.0 and d['inf_rule_steps_selfcal'] == 0 and d['inf_kmc_rulej_stepwins'] == 1
    with open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra88_pass1.env'), encoding='utf-8') as f: env = f.read()
    assert 'LAB_OVR_FILE=configs/presets/cg27a_kra88.overrides.json' in env


def test_belief_readout_runs(capsys):
    torch.manual_seed(0)
    ph = {'parent': 'is a child of', 'grand': 'is a grandchild of', 'mgr': 'reports to', 'skip': 'reports via'}
    roots = ['R%d' % i for i in range(4)]; mids = ['M%d' % i for i in range(8)]; leaves = ['L%d' % i for i in range(16)]
    par = {m: roots[i // 2] for i, m in enumerate(mids)}; par.update({l: mids[i // 2] for i, l in enumerate(leaves)})
    W = {'parent': par, 'mgr': {}, 'moves': {}, 'planted': [(0, '', 'grand', l, par[par[l]]) for l in leaves[:10]]}
    names = roots + mids + leaves; NI = {n: i for i, n in enumerate(names)}; DN = sorted(names); DP = {n: i for i, n in enumerate(DN)}
    Z = F.normalize(torch.randn(len(names), 16), dim=-1); DI = torch.tensor([NI[n] for n in DN])
    OP = {ph['parent']: torch.randn(16, 16), ph['grand']: torch.randn(16, 16)}
    rules = {ph['grand']: (ph['parent'], ph['parent'])}
    m = torch.nn.Linear(1, 1)
    m.__dict__['_ra_written'] = {(ph['grand'], l, par[par[l]]): 1 for l in leaves[10:13]}
    m.__dict__['_ra_written'][(ph['grand'], leaves[13], roots[0] if par[par[leaves[13]]] != roots[0] else roots[1])] = 1
    m.__dict__['_rj_retr'] = {(ph['grand'], leaves[14], roots[2]): 1}
    tg = [(0, l, ph['grand'], par[par[l]]) for l in leaves[10:16]]
    c = Config(); c.inf_kmc_rulej_belief = 1
    K._belief_readout(m, c, 2, W, ph, {0}, rules, OP, lambda O, v: v @ O, Z, NI, DI, DN, DP, tg, [])
    out = capsys.readouterr().out
    assert '[ROUTE J, BELIEF IN THE TRACES | visit 3] kra88 readout' in out and 'unavailable' not in out, out
    for g in ('READ (planted composites) n 10', 'WRITTEN, right n 3', 'WRITTEN, WRONG n 1', 'HELD BACK, never written n 2', 'RETRACTED n 1', 'NEVER-READ families: none'):
        assert g in out, (g, out)
