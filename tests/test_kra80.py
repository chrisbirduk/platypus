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
