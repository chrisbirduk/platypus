"""kra80: the memory guard's limit fixed in GB (inf_mem_guard_gb), the same on every card."""
from platypus.inference.sleep import _mem_guard_limit


class _C:
    def __init__(s, frac, gb): s.inf_mem_guard = frac; s.inf_mem_guard_gb = gb


def test_fraction_as_before():
    lim, _ = _mem_guard_limit(_C(0.6, 0), 79.3); assert abs(lim - 0.6 * 79.3) < 1e-9


def test_fixed_gb_same_on_both_cards():
    a, _ = _mem_guard_limit(_C(0.6, 57), 79.3); b, _ = _mem_guard_limit(_C(0.6, 57), 94.0); assert a == b == 57
    assert 55.0 < a                           # kra78's 52-55 GB peaks no longer fire it on an 80 GB card


def test_small_card_still_protected():
    lim, why = _mem_guard_limit(_C(0.6, 57), 39.4); assert abs(lim - 0.85 * 39.4) < 1e-9 and 'does not fit' in why


# familiar chunks by accessor variety (inf_bytes_av, readout)
import random
import torch
from platypus.config import Config
from platypus.model import Model
from platypus.inference.bprobe import _av_lexicon, _cover, bprobe_readout
import platypus.inference.bytenames as bn


def _world(n=600, seed=0):
    rs = random.Random(seed); syl = ['ka', 'mi', 'to', 'ra', 'ves', 'lo', 'du', 'sen', 'qui', 'zo', 'an', 'bel']
    names = [''.join(rs.choice(syl) for _ in range(rs.randint(2, 3))).capitalize() for _ in range(80)]
    rels = ['is a child of', 'is supervised by', 'works with', 'reports to']
    return [f"{rs.choice(names)} {rs.choice(rels)} {rs.choice(names)}.".encode() for _ in range(n)]


def test_av_off_by_default():
    assert int(Config().inf_bytes_av) == 0


def test_av_finds_frames_not_names():
    rows = [r.replace(b' ', b'') for r in _world()]
    lex = _av_lexicon(rows, cmin=20, minl=6, amin=5)
    assert b'issupervisedby' in lex and b'isachildof' in lex
    ed, ins = _cover(b'Kamitoissupervisedby' + b'Vesra.', lex)
    assert 6 in ed and 20 in ed                                       # the frame's two edges: the names stay whole


def test_av_readout_runs(capsys):
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024
    c.inf_bytes_bprobe_side_steps = 40; c.inf_bytes_av = 1
    torch.manual_seed(0); m = Model(c); m.eval()
    bn._BY['res'].clear()
    for r in _world(500): bn._BY['res'].append(r)
    bprobe_readout(m, c, 1)
    out = capsys.readouterr().out
    assert 'FAMILIAR CHUNKS + THE TRUNK | visit 2' in out and 'RULE-WORLD FACTS PARSED ON SPACE-FREE TEXT' in out, out[-800:]
