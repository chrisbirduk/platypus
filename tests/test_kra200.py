"""kra200: gated fact replay (inference.consgate) - only conclusions whose premises have independent read evidence reach the trunk."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class ConsGate(unittest.TestCase):
    def _store(self):
        it, rel = [], {}
        def add(s, k='real', **kw):
            i = len(it); it.append(dict(s=s.encode(), k=k, d=0, **kw))
            a, r, b = s.rstrip('.').split(' ', 1)[0], ' '.join(s.rstrip('.').split(' ')[1:-1]), s.rstrip('.').split(' ')[-1]
            rel.setdefault((a.encode(), r.encode()), {}).setdefault(b.encode(), []).append(i); return i
        p1 = [add('Lumira is a child of Dokora.') for _ in range(3)]          # confirmed: stated three times
        p2 = [add('Dokora is a child of Venaro.') for _ in range(2)]          # confirmed: twice
        f1 = add('Lumira is a child of Zebaro.')                              # a false record read once
        sup = [add('Tavira is a child of Gomela.', sup=True), add('Tavira is a child of Gomela.')]   # one superseded copy
        own = [add('Gomela is a child of Rusoka.'), add('Gomela is a child of Rusoka.', k='inf')]   # the second is the model's own note
        S = dict(it=it, rel=rel, idx={})
        conc = [dict(A='Lumira', C='Venaro', src=(p1[0], p2[0])), dict(A='Lumira', C='Zebaro', src=(f1, p2[0])),
                dict(A='Tavira', C='Rusoka', src=(sup[1], own[0])), dict(A='Kelo', C='Mava')]
        return S, conc

    def test_filter_and_report(self):
        from types import SimpleNamespace
        from platypus.inference.consgate import cons_gate
        S, conc = self._store()
        out, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2), S, conc, {('Lumira', 'Venaro')})
        self.assertEqual([(c['A'], c['C']) for c in out], [('Lumira', 'Venaro')])   # a false premise, a superseded copy, an own note, no source: held back
        self.assertIn('PASS 1 (probe-true 1.00)', msg); self.assertIn('HELD BACK 3', msg); self.assertIn('no premise record 1', msg); self.assertNotIn('{', msg)
        out2, msg2 = cons_gate(SimpleNamespace(inf_cons_gate=2, inf_cons_gate_k=2), S, conc, None)
        self.assertEqual(len(out2), 4); self.assertIn('REPORT ONLY', msg2)

    def test_uncontested_rule_keeps_single_uncontested_premises(self):
        from types import SimpleNamespace
        from platypus.inference.consgate import cons_gate
        S, conc = self._store()
        out, msg = cons_gate(SimpleNamespace(inf_cons_gate=1, inf_cons_gate_k=2, inf_cons_gate_rule='uncontested'), S, conc, {('Lumira', 'Venaro'), ('Tavira', 'Rusoka')})
        self.assertEqual(sorted((c['A'], c['C']) for c in out), [('Lumira', 'Venaro'), ('Tavira', 'Rusoka')])   # the contested false premise and no-source held
        self.assertIn('support 1, contested 1 (0.00)', msg); self.assertIn('count rule would hold back 3', msg); self.assertIn('uncontested rule 2', msg); self.assertNotIn('{', msg)
        self.assertEqual(str(__import__('platypus.config', fromlist=['Config']).Config().inf_cons_gate_rule), 'count')

    def test_off_by_default_and_hooked(self):
        from platypus.config import Config
        self.assertEqual(int(Config().inf_cons_gate), 0)
        src = open(os.path.join(ROOT, 'platypus', 'inference', 'sleep.py')).read()
        self.assertIn("pool_,gm_=_cgate(cfg,S_,pool_,tg2_|tg3_", src)   # kra205 adds the visit argument
        self.assertLess(src.index('_cgate(cfg,S_,pool_'), src.index("if not pool_: _INFM.pop('force',None); return r0_"))


class BindingContrast(unittest.TestCase):
    def test_off_by_default_hooked_and_reported(self):
        from platypus.config import Config
        from platypus.inference import distill as Dm
        self.assertEqual(float(Config().inf_distill_read_varset_contrast), 0.0)
        src = open(os.path.join(ROOT, 'platypus', 'inference', 'distill.py')).read()
        self.assertIn("vsd[r9] = nC2", src); self.assertIn("c_ = c_ + vcw * F.softplus(dz9)", src)
        t = Dm._swap_line({'rd': {'swap': [1.0]}, 'rd_swap_n': [3, 0], 'rd_var': [2], 'bind': [0.0, 1.0, 1.0]})
        self.assertIn('BINDING CONTRAST (kra200', t); self.assertIn('0.67 (first 200)', t); self.assertNotIn('{', t)


class SelfwriteGate(unittest.TestCase):
    def test_record_gate_writes_only_recorded_chains(self):
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from platypus.inference import realchain as R
        R._RC.clear(); L = [(f'Ab{i}', 'in', f'Bb{i}', 'in', f'Cc{i}') for i in range(10)]
        R._RC.update(allc=L, train=[], test=[], rd_t=-0.5, pairs={(c[0], c[2]) for c in L} | {(c[2], c[4]) for c in L[:6]})
        def fake(model, prompts, sl, n=60, lp=False):
            out = [('Bb' + p.decode()[2:].split(' ')[0]) if p.startswith(b'Ab') else ('Cc' + p.decode()[2:].split(' ')[0]) for p in prompts]
            return (out, [-2.0] * len(out)) if lp else out                     # every answer below the confidence cut
        g0 = R._greedy_batch; R._greedy_batch = fake; out = io.StringIO()
        try:
            with redirect_stdout(out): R._selfwrite(None, SimpleNamespace(inf_rchain_selfwrite=50, inf_rchain_selfwrite_gate='record', inf_belief_notrunk=1), 0, 0)
            n_rec = len(R._RC['selfw']); R._RC['selfw'] = {}
            with redirect_stdout(out): R._selfwrite(None, SimpleNamespace(inf_rchain_selfwrite=50, inf_rchain_selfwrite_gate='', inf_belief_notrunk=1), 0, 0)
            n_conf = len(R._RC['selfw'])
        finally: R._greedy_batch = g0
        self.assertEqual(n_rec, 6); self.assertEqual(n_conf, 0); self.assertNotIn('unavailable', out.getvalue())


class GraduateOnHarm(unittest.TestCase):
    def test_resets_only_stale_old_slots(self):
        import io, torch
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from platypus.inference import residual as Rz, store as St
        class M(torch.nn.Module):
            def __init__(s):
                super().__init__(); s.film_codes = torch.nn.Parameter(torch.ones(3, 4)); s.__dict__['_ngp'] = {k: [torch.nn.Embedding(5, 2)] for k in range(3)}
        m = M()
        for k in range(3): torch.nn.init.ones_(m.__dict__['_ngp'][k][0].weight)
        def fake_bpc(model, get, sl, n=15, skip=0):                             # slot 0 is better with its parts off (stale), slot 1 worse (they help)
            on = bool(model.film_codes[sl].abs().sum() > 0)
            return {0: (2.13 if on else 2.01), 1: (1.80 if on else 1.92), 2: (1.90 if on else 1.70)}[sl]
        b0 = St.bpc; St.bpc = fake_bpc; out = io.StringIO()
        try:
            with redirect_stdout(out): Rz.grad_harm(m, SimpleNamespace(inf_grad_harm_m=0.01, brake_eval_skip=15, inf_grad_harm_n=8), {0: None, 1: None, 2: None}, [0, 1, 2], lambda d: d, 2, 'visit 2')
        finally: St.bpc = b0
        v = out.getvalue()
        self.assertTrue(bool((m.film_codes[0] == 0).all())); self.assertEqual(float(m.__dict__['_ngp'][0][0].weight.abs().sum()), 0.0)   # stale: reset
        self.assertTrue(bool((m.film_codes[1] == 1).all())); self.assertTrue(bool((m.film_codes[2] == 1).all()))   # helpful kept; the current domain never touched
        self.assertIn('RESET', v); self.assertIn('kept', v); self.assertNotIn('{', v.replace('resets so far {0: 1}', ''))
        from platypus.config import Config
        self.assertEqual(int(Config().inf_grad_harm), 0)
        self.assertIn("grad_harm(model,cfg,vals,sorted(set(seen_d)),_S,t,", open(os.path.join(ROOT, 'platypus', 'runner.py')).read())


if __name__ == '__main__':
    unittest.main()
