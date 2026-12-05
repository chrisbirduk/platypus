"""4 Dec 2026 kra73: the evidence gate - the familiarity gate's second check also passes when the fast store holds a live sentence 'A r ...'."""
import platypus  # noqa: F401  (links the late module names)
from platypus.inference.distill import _fm_evidence_fn, _fm_evid_report


class _Cfg:
    inf_fm_evid = 1; inf_fm_gate = 1; inf_fm_cost = 1


def _store():
    return {'it': [{'s': b'Quikaed is a child of Belzomon.', 'd': 0},
                   {'s': b'Ravelo works with Dutar near Quikaed.', 'd': 0},
                   {'s': b'Zorbel is supervised by Kamisen.', 'd': 1, 'gone': 1},          # evicted: no evidence
                   {'s': b'Tarmi is a child of Lodu.', 'd': 0},
                   {'s': b'Tarmi is a child of Senqui, as read later.', 'd': 0}],        # a later sentence wins
            'df': {b'Quikaed': 3, b'Ravelo': 1, b'Tarmi': 2, b'Belzomon': 1}}


def test_off_by_default():
    from platypus.config import Config
    assert int(Config().inf_fm_evid) == 0


def test_evidence_reads_the_object_of_a_live_sentence():
    ev = _fm_evidence_fn(_store())
    assert ev('Quikaed', 'is a child of') == 'Belzomon'
    assert ev('Ravelo', 'works with') == 'Dutar near Quikaed'
    assert ev('Quikaed', 'works with') is None                                 # Quikaed is read, but never as the subject of 'works with'
    assert ev('Belzomon', 'is a child of') is None                             # an OBJECT of the relation is not evidence for it as subject
    assert ev('Zorbel', 'is supervised by') is None                            # evicted sentences are not evidence
    assert ev('Tarmi', 'is a child of') == 'Senqui'                            # the most recent sentence


def test_report_runs_and_blocks_never_read(capsys):
    S_ = _store(); bysub = {'Quikaed': {'is a child of': 'Belzomon'}}
    A_ = [(True, 0.9)]; nm_list = [('Kamitar', 'is a child of')]               # a fresh name: never read, so never answered
    B_ = [(True, False, 0.8), (True, False, 0.7)]; sub_list = [('Quikaed', 'works with'), ('Ravelo', 'works with')]; Ba = ['Lodu', 'Dutar near Quikaed']
    K_ = [(True, 0.9)]; kq_list = [('Quikaed', 'is a child of')]
    D_ = [(True, 0.9, 'Ravelo', 'works with', 'Dutar near Quikaed', 'Dutar near Quikaed')]
    _fm_evid_report(_Cfg(), S_, bysub, A_, B_, K_, nm_list, sub_list, kq_list, 2, D_, Ba)
    out = capsys.readouterr().out
    assert 'EVIDENCE GATE | visit 3' in out
    assert '(a) fresh names 0.00' in out                                       # the made-up name is not read: blocked
    assert 'NO sentence \'A r\' in the store 1, given a stored name 0.00' in out   # Quikaed works with: no evidence -> blocked
    assert 'the evidence gate lets through 1' in out                           # Ravelo works with: read, not recorded -> answered


def test_merged_phrasings_count_as_evidence_kra74():
    S_ = _store(); S_['it'].append({'s': b'Ravelo answers to Kamitar.', 'd': 0})
    eqm = {'reports to': {'reports to', 'answers to'}, 'answers to': {'answers to', 'reports to'}}
    assert _fm_evidence_fn(S_)('Ravelo', 'reports to') is None                # exact wording only: no sentence
    assert _fm_evidence_fn(S_, eqm)('Ravelo', 'reports to') == 'Kamitar'       # a merged phrasing was read
    assert _fm_evidence_fn(S_, eqm)('Kamitar', 'reports to') is None           # still only as the subject


def test_system_answer_readout_kra74(capsys):
    class C2(_Cfg):
        inf_fm_evid_para = 1; inf_fm_answer_read = 1
    S_ = _store(); S_['it'].append({'s': b'Ravelo answers to Kamitar.', 'd': 0}); S_['df'][b'Ravelo'] = 2
    eqm = {'reports to': {'reports to', 'answers to'}, 'answers to': {'answers to', 'reports to'}}
    D_ = [(False, 0.5, 'Ravelo', 'reports to', 'Lodu', 'Kamitar'), (False, 0.5, 'Tarmi', 'reports to', 'Lodu', 'Senqui')]
    _fm_evid_report(C2(), S_, {}, [], [], [], [], [], [], 0, D_, [], eqm)
    out = capsys.readouterr().out
    assert 'MERGED PHRASINGS (kra74): exact wording alone finds a sentence for 0.00' in out and 'with merged phrasings 0.50' in out
    assert 'SYSTEM ANSWER' in out and 'right 0.50, WRONG 0.00' in out
