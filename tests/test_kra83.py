"""kra83: simpler (reconstruction and the parallel JEPA memory off in the preset) + slot-matched replaceability with the state change and the combined score."""
import json
import os
import torch
from platypus.config import Config
from platypus.model import Model
import platypus.inference.probes as pr
from platypus.inference.swap import bench_swap

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_default_off():
    assert int(Config().inf_bench_swap_slot) == 0


def test_preset_changes():
    p = os.path.join(HERE, 'configs', 'presets', 'cg27a_kra83.overrides.json')
    if not os.path.exists(p): return
    with open(p, encoding='utf-8') as f: d = json.load(f)
    assert d['recon_w'] == 0 and d['inf_jmem'] == 0 and d['inf_bench_swap_slot'] == 1 and d['inf_bench_swap'] == 1


def test_slot_swap_readout_runs(capsys, monkeypatch):
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024
    c.inf_bench_swap_n = 40; c.inf_bench_swap_k = 3; c.inf_bench_swap_slot = 1
    torch.manual_seed(0); m = Model(c); m.eval(); m.__dict__['_t2s'] = {0: 0}
    people = ['Marie Curie', 'Ada Lovelace', 'Alan Turing', 'Grace Hopper', 'Emmy Noether']
    docs = [f"{p} was born in {city} and worked on {w} for many years. Later {p} moved to {c2} with a dental surgeon."
            for p in people for city, c2, w in (('Warsaw', 'Paris', 'radium'), ('London', 'Leeds', 'engines'), ('Wilmslow', 'Bath', 'logic'))]
    G = {'ent_name': {str(i): n for i, n in enumerate(people + ['Warsaw', 'Paris', 'London', 'Leeds', 'Wilmslow', 'Bath'])}, 'ent_type': {}, 'docs': {'0': docs * 2}}
    monkeypatch.setattr(pr, '_bench', lambda cfg: G)
    bench_swap(m, c, lambda d: 0, 1)
    out = capsys.readouterr().out
    assert 'NAMES ARE REPLACEABLE | visit 2' in out and 'unavailable' not in out, out[-600:]
    assert 'slot-matched for' in out and 'STATE change best fit' in out and 'COMBINED z(state) - z(bits)' in out and 'BOTH LESS' in out, out[-600:]
