"""kra86: the seeded reader trains for rated confirmation without the wording readout (bug fix); top-tenth confirmation;
a step write is kept while the trunk's step by step still derives it; the routes-disagree readout."""
import json
import os
import numpy as np
import pytest
from platypus.config import Config
import platypus.inference.premises as P

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.environ.get('LR_DISTANT', '')


def test_defaults_off():
    c = Config()
    assert int(c.inf_rti_reader) == 0 and int(c.inf_kmc_rulej_retract_both) == 0


def test_preset_changes():
    p = os.path.join(HERE, 'configs', 'presets', 'cg27a_kra86.overrides.json')
    if not os.path.exists(p): return
    with open(p, encoding='utf-8') as f: d = json.load(f)
    assert d['inf_rti_reader'] == 1 and d['inf_rti_conf_q'] == 0.9 and d['inf_kmc_rulej_retract_both'] == 1
    assert d['inf_premises_wording'] == 0 and d['inf_rti_conf_rated'] == 1 and d['inf_rcode_reader'] > 0
    with open(os.path.join(HERE, 'configs', 'presets', 'cg27a_kra86_pass1.env'), encoding='utf-8') as f: env = f.read()
    assert 'LAB_OVR_FILE=configs/presets/cg27a_kra86.overrides.json' in env


def test_rated_confirmation_uses_scores(capsys):
    """with reader scores, only a top-rated relational record confirms; without them, any does (the fallback line)"""
    c = Config(); c.inf_rti_tentative = 1; c.inf_rti_conf_rated = 1; c.inf_rti_conf_q = 0.9; c.inf_rti_conf_docs = 0; c.inf_rti_conf_min = 1
    RD = [(5, 'Ann', 'Bob', 'met', 'met', 2, True, 'Ann met Bob'), (6, 'Cat', 'Dan', 'met', 'met', 2, False, 'Cat met Dan')]
    RD += [(7 + i, 'X%d' % i, 'Y%d' % i, 'and', 'and', 1, False, '') for i in range(18)]
    def ledger():
        return {('Ann', 'Bob'): dict(vis=0, tent=True, ndv=1, truth=True), ('Cat', 'Dan'): dict(vis=0, tent=True, ndv=1, truth=False)}
    P._PM['rti'] = ledger(); P._PM['rdscore'] = np.r_[5.0, -5.0, np.zeros(18)]
    P._rret_judge(c, RD, 30, 2)
    W = P._PM['rti']; assert W[('Ann', 'Bob')]['state'] == 'confirmed' and W[('Cat', 'Dan')].get('state') != 'confirmed'
    P._PM['rti'] = ledger(); P._PM.pop('rdscore')
    P._rret_judge(c, RD, 30, 2)
    assert 'rated confirmation unavailable' in capsys.readouterr().out and P._PM['rti'][('Cat', 'Dan')]['state'] == 'confirmed'


@pytest.mark.skipif(not os.path.exists(DIST), reason='LR_DISTANT (local distant set) not available')
def test_reader_trains_without_wording(capsys, monkeypatch):
    """the bug: rdscore was set only under inf_premises_wording. kra86: inf_rti_reader 1 trains it with the wording readout off"""
    import torch
    from platypus.model import Model
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024
    c.inf_premises = 1; c.inf_premises_path = DIST; c.inf_premises_wording = 0; c.inf_rti_reader = 1; c.inf_rti_conf_rated = 1
    c.inf_bench = 'embedded'; c.inf_rcode_reader = 0.5; c.inf_premises_seed = 2000; c.inf_premises_seed_ctx = 1; c.inf_premises_visits = 2
    torch.manual_seed(0); m = Model(c); m.eval(); m.__dict__['_t2s'] = {0: 0, 1: 1, 2: 2}
    monkeypatch.setattr(P, '_rti_propose', lambda *a, **k: None)
    P._PM.clear(); P.premises_readout(m, c, lambda d: 0, 1)
    out = capsys.readouterr().out
    assert '[READER FOR CONFIRMATION | visit 2]' in out, out[-800:]
    assert P._PM.get('rdscore') is not None and len(P._PM['rdscore']) == len([r for r in P._PM['R'] if r[0] < round(P._PM['ND'])])
    assert 'WORDING READER, self-trained' not in out and 'WORDING READER unavailable' not in out
