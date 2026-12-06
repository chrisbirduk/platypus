"""kra82: latent search by energy (route J readout) and names are replaceable (trunk readout) - off by default; the swap readout runs."""
import torch
from platypus.config import Config
from platypus.model import Model
import platypus.inference.probes as pr
from platypus.inference.swap import bench_swap, _auc


def test_defaults_off():
    c = Config(); assert int(c.inf_kmc_rulej_e2) == 0 and int(c.inf_bench_swap) == 0


def test_auc():
    assert _auc([0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1]) == 1.0


def test_swap_readout_runs(capsys, monkeypatch):
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.inf_bench_swap_n = 40; c.inf_bench_swap_k = 3
    torch.manual_seed(0); m = Model(c); m.eval(); m.__dict__['_t2s'] = {0: 0}
    people = ['Marie Curie', 'Ada Lovelace', 'Alan Turing', 'Grace Hopper', 'Emmy Noether']
    docs = [f"{p} was born in {city} and worked on {w} for many years. Later {p} moved to {c2} with a dental surgeon."
            for p in people for city, c2, w in (('Warsaw', 'Paris', 'radium'), ('London', 'Leeds', 'engines'), ('Wilmslow', 'Bath', 'logic'))]
    G = {'ent_name': {str(i): n for i, n in enumerate(people + ['Warsaw', 'Paris', 'London', 'Leeds', 'Wilmslow', 'Bath'])}, 'ent_type': {}, 'docs': {'0': docs * 2}}
    monkeypatch.setattr(pr, '_bench', lambda cfg: G)
    bench_swap(m, c, lambda d: 0, 1)
    out = capsys.readouterr().out
    assert 'NAMES ARE REPLACEABLE | visit 2' in out and 'unavailable' not in out, out[-500:]
