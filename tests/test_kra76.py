"""5 Dec 2026 kra76: separators chosen by description length (any content); read answers taught with a never-taught control fifth."""
import random
import platypus  # noqa: F401  (links the late module names)
from platypus.config import Config
from platypus.inference.bytenames import _sep_mdl
from platypus.inference.distill import _fm_teach_ctl


def test_options_off_by_default():
    c = Config(); assert int(c.inf_bytes_sep_mdl) == 0 and int(c.inf_fm_teach_read) == 0


def _prose(n=600, seed=0):
    rs = random.Random(seed); syl = ['ka', 'mi', 'to', 'ra', 'ves', 'lo', 'du', 'sen', 'tar', 'bel']
    words = [''.join(rs.choice(syl) for _ in range(rs.randint(1, 3))) for _ in range(300)]
    return [' '.join(rs.choice(words[:30]) if rs.random() < 0.5 else rs.choice(words) for _ in range(rs.randint(6, 14))) + '.' for _ in range(n)]


def test_prose_learns_the_space():
    assert ' ' in _sep_mdl(_prose())


def test_code_learns_the_space_despite_indentation():
    rs = random.Random(1); names = ['value', 'result', 'items', 'count', 'total', 'node', 'key', 'data']
    T = [' ' * (4 * rs.randint(0, 3)) + f"{rs.choice(names)} = {rs.choice(names)}({rs.choice(names)}, {rs.choice(names)})" for _ in range(800)]
    S = _sep_mdl(T)
    assert ' ' in S and '(' in S and not (set('aeiou') & S)


def test_control_fifth_is_fixed():
    xs = [(f"Name{i}", 'is a child of', f"Other{i}") for i in range(500)]
    k = sum(_fm_teach_ctl(*x) for x in xs); assert 60 <= k <= 140 and [_fm_teach_ctl(*x) for x in xs[:20]] == [_fm_teach_ctl(*x) for x in xs[:20]]


def test_small_sample_takes_no_letters():
    T = [l for l in _prose(120, 3)]
    S = _sep_mdl(T); assert ' ' in S and not (set('abcdefghijklmnopqrstuvwxyz') & S)


def test_a_byte_that_stands_alone_is_not_a_separator():
    rs = random.Random(5); T = []
    for s in _prose(400, 7):
        w = s[:-1].split(' ')
        for _ in range(3): w.insert(rs.randint(0, len(w)), rs.choice(['I', 'I', 'I', 'It', 'In']))
        T.append(' '.join(w) + '.')
    S = _sep_mdl(T); assert ' ' in S and 'I' not in S
