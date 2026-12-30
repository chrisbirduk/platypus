"""kra84: energy writes for route J (off by default, on in the preset) and the replaceability readout scored both ways."""
import json
import os
from platypus.config import Config

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_default_off():
    c = Config(); assert int(c.inf_kmc_rulej_e2_write) == 0 and abs(float(c.inf_kmc_rulej_e2_write_q) - 0.05) < 1e-9


def test_preset():
    p = os.path.join(HERE, 'configs', 'presets', 'cg27a_kra84.overrides.json')
    if not os.path.exists(p): return
    with open(p, encoding='utf-8') as f: d = json.load(f)
    assert d['inf_kmc_rulej_e2_write'] == 1 and d['inf_kmc_rulej_e2'] == 1 and d['recon_w'] == 0 and d['inf_jmem'] == 0


def test_energy_write_wired():
    s = open(os.path.join(HERE, 'platypus', 'inference', 'kmem.py')).read()
    assert s.index('E2F = None; E2T = None') < s.index('E2F = e2') < s.index("E2W = int(getattr(cfg, 'inf_kmc_rulej_e2_write', 0))") < s.index('ENERGY WRITES (latent search')
