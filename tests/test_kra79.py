"""6 Dec 2026 kra79: word boundaries from the trunk with no separator byte (readout)."""
import collections, random
import torch
import platypus  # noqa: F401
from platypus.config import Config
from platypus.model import Model
from platypus.inference.bprobe import _strip, bprobe_readout
import platypus.inference.bytenames as bn


def test_off_by_default():
    assert int(Config().inf_bytes_bprobe) == 0


def test_strip_keeps_space_positions():
    s, gb = _strip(b'Quikaed is a child of Belzomon.')
    assert s == b'Quikaedisachildof' + b'Belzomon.' and gb == {7, 9, 10, 15, 17}


def test_readout_runs_on_a_tiny_model(capsys):
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.inf_bytes_bprobe_side_steps = 40
    torch.manual_seed(0); m = Model(c); m.eval()
    rs = random.Random(0); syl = ['ka', 'mi', 'to', 'ra', 'ves', 'lo', 'du', 'sen']
    names = [''.join(rs.choice(syl) for _ in range(3)).capitalize() for _ in range(40)]
    bn._BY['res'].clear()
    for _ in range(400): bn._BY['res'].append(f"{rs.choice(names)} is a child of {rs.choice(names)}.".encode())
    bprobe_readout(m, c, 1)
    out = capsys.readouterr().out
    assert 'WORD BOUNDARIES FROM THE TRUNK | visit 2' in out
