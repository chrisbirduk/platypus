"""kra81: the ledger gate's confidence threshold and simulated eviction (readout); recurring stretches between familiar chunks kept whole."""
import torch
from platypus.config import Config
from platypus.model import Model
from platypus.inference.bprobe import bprobe_readout
import platypus.inference.bytenames as bn
from tests.test_kra80 import _world


def test_defaults_off():
    c = Config(); assert float(c.inf_fm_ledger_conf) == 0.0 and int(c.inf_fm_evict_sim) == 0 and int(c.inf_bytes_av_segmin) == 0


def test_av_readout_with_segments(capsys):
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024
    c.inf_bytes_bprobe_side_steps = 40; c.inf_bytes_av = 1; c.inf_bytes_av_segmin = 2
    torch.manual_seed(0); m = Model(c); m.eval()
    bn._BY['res'].clear()
    for r in _world(500): bn._BY['res'].append(r)
    bprobe_readout(m, c, 1)
    out = capsys.readouterr().out
    assert "FAMILIAR CHUNKS + THE READER'S OWN BYTE LM | visit 2" in out and 'unavailable' not in out, out[-600:]
