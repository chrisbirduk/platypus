"""5 Dec 2026 kra75: batched greedy decoding gives exactly the row-by-row answers; the consolidation ledger records read answers."""
import torch
import platypus  # noqa: F401  (links the late module names)
from platypus.config import Config
from platypus.model import Model
from platypus.inference.distill import _dw_greedy, _dw_greedy_many, _dwg_prefetch, _DWG, _fm_consol_report
from platypus.inference.rem import _inf_gen, _inf_gen_many, _inf_gen_prefetch, _IG


def _tiny():
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024
    torch.manual_seed(0); m = Model(c)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad: p.add_(0.3 * torch.randn_like(p))
    m.eval(); return c, m


def test_options_off_by_default():
    assert int(Config().inf_fm_consol) == 0


def test_batched_greedy_matches_row_by_row():
    c, m = _tiny()
    items = [(f"It is on record that Kam{'i' * k} works with ".encode(), k % 2) for k in range(9)]
    assert [_dw_greedy(m, p, sl, 12) for p, sl in items] == _dw_greedy_many(m, items, 12)
    with _dwg_prefetch(m, items, 12):
        assert _DWG['cache'] is not None
        assert [_dw_greedy(m, p, sl, 12) for p, sl in items] == _dw_greedy_many(m, items, 12)
    assert _DWG['cache'] is None                                               # nothing kept after the block


def test_batched_generation_matches_and_cache_drops_on_weight_change():
    c, m = _tiny()
    gi = [(f"Tarmi{'x' * k} is a child of ", k % 2) for k in range(7)] + [("y" * 80 + " is a child of ", 0)]
    ref = [_inf_gen(m, c, x, sl, False) for x, sl in gi]
    assert ref == _inf_gen_many(m, c, gi, False)
    _inf_gen_prefetch(m, c, gi, False); assert _IG['cache'] is not None
    with torch.no_grad(): m.embed.weight.add_(1.0)                             # the weights change: the prefetched answers must not be used
    after = [_inf_gen(m, c, x, sl, False) for x, sl in gi]
    assert _IG['cache'] is None and after == _inf_gen_many(m, c, gi, False)


class _Cfg:
    inf_fm_evid_para = 0; inf_fm_consol = 1; inf_fm_consol_n = 64


def test_consolidation_ledger(capsys):
    class M: pass
    model = M(); S_ = {'it': [{'s': b'Quikaed is a child of Belzomon.', 'd': 0}], 'df': {b'Quikaed': 1}}
    D_ = [(False, 0.5, 'Quikaed', 'is a child of', 'Lodu', 'Belzomon', 0), (False, 0.5, 'Tarmi', 'works with', 'Lodu', 'Dutar', 0)]
    _fm_consol_report(model, _Cfg(), S_, {}, D_, {}, 1, lambda A, r, d: ('x', 0.1))
    assert model.__dict__['_fm_cons'] == {('Quikaed', 'is a child of', 'Belzomon', 0): 1}   # only the fact answered right from a read sentence
    S_['it'][0]['gone'] = 1                                                    # evicted; the trunk answers right at the next visit
    _fm_consol_report(model, _Cfg(), S_, {}, [], {}, 2, lambda A, r, d: ('Belzomon', 0.9))
    out = capsys.readouterr().out
    assert 'asked again from EARLIER visits (1): TRUNK ALONE right 1.00' in out and 'UNKNOWN (sentence gone, never recorded) 1.00' in out


class _CfgL:
    inf_fm_evid_para = 0; inf_fm_consol = 1; inf_fm_consol_n = 64; inf_fm_ledger_gate = 1; inf_fm_teach_read = 1


def test_ledger_gate_lets_the_trunk_answer_a_taught_evicted_fact(capsys):
    from platypus.inference.distill import _fm_teach_ctl
    class M: pass
    A, r, B = 'Quikaed', 'is a child of', 'Belzomon'
    assert not _fm_teach_ctl(A, r, B)                                          # a taught fact (not in the control fifth)
    model = M(); S_ = {'it': [{'s': b'Quikaed is a child of Belzomon.', 'd': 0}], 'df': {b'Quikaed': 1}}
    _fm_consol_report(model, _CfgL(), S_, {}, [(False, 0.5, A, r, 'Lodu', B, 0)], {}, 1, lambda A, r, d: ('x', 0.1))
    S_['it'][0]['gone'] = 1
    _fm_consol_report(model, _CfgL(), S_, {}, [], {}, 2, lambda A, r, d: ('Belzomon', 0.9))
    out = capsys.readouterr().out
    assert 'UNKNOWN (sentence gone, never recorded) 1.00' in out and 'WITH THE LEDGER GATE (a taught fact whose sentence is gone: the trunk answers): SYSTEM right 1.00, wrong 0.00, unknown 0.00' in out
