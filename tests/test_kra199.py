"""kra199: stepping gates and the marginal over bridges (inference.realchain), MDL tiers and a true no-learning arm in the loop readout."""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import torch, numpy as np
    HAVE = True
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, 'needs torch')
class StepGates(unittest.TestCase):
    def _chains(self, n=60, seed=0):
        rs = np.random.RandomState(seed)
        L = [(f'A{i}', 'in', f'B{i}', 'in', f'C{i}') for i in range(n)]
        rd = rs.rand(n) < 0.6; b1 = [c[2] if rs.rand() < 0.9 else 'X' for c in L]; c2 = [c[4] if r else 'Z' for c, r in zip(L, rd)]
        rd = np.array([y == c[4] for y, c in zip(c2, L)]); PRS = {(c[0], b) for c, b in zip(L, b1)} | {(b, y) for b, y in zip(b1, c2) if y != 'Z'}
        l1 = np.where(rd, -0.2, -1.5) + 0.1 * rs.randn(n); l2 = np.where(rd, -0.3, -1.2) + 0.1 * rs.randn(n)
        vd = np.array([(c[0], b) in PRS and (b, y) in PRS for b, y, c in zip(b1, c2, L)])
        return L, b1, c2, l1, l2, rd, vd, PRS

    def test_gates_learned_on_taught_then_applied(self):
        from platypus.inference import realchain as R
        R._RC.clear(); L, b1, c2, l1, l2, rd, vd, PRS = self._chains()
        g = np.minimum(l1, l2) >= np.quantile(np.minimum(l1, l2)[rd], 0.25)
        t = R._step_gates(L, b1, c2, l1, l2, rd, vd, g, True, PRS, {}, set())
        for k in ('CONFIDENCE', 'RECORD:', 'RECORD OR CONFIDENT', 'RECORD AND CONFIDENT', 'LEARNED (fit on taught)'): self.assertIn(k, t)
        R._RC['pairc'] = {k: 2 for k in list(PRS)[:20]}; t3 = R._step_gates(L, b1, c2, l1, l2, rd, vd, g, False, PRS, {}, set())
        self.assertIn('RECORD, BOTH LINKS SEEN TWICE (kra201)', t3); self.assertNotIn('{', t3)
        self.assertIsNotNone(R._RC.get('lgate'))
        L2, b2, c22, m1, m2, rd2, vd2, PRS2 = self._chains(seed=1)
        t2 = R._step_gates(L2, b2, c22, m1, m2, rd2, vd2, np.ones(len(L2), bool), False, PRS2, {}, set())   # TEST: the gate fitted on taught is reused
        self.assertIn('LEARNED (fit on taught): answered', t2); self.assertNotIn('nan', t2.split('LEARNED')[1][:40])

    def test_marginal_over_bridges_recovers_a_wrong_greedy_bridge(self):
        from types import SimpleNamespace
        from platypus.inference import realchain as R
        R._RC.clear(); L = [(f'A{i}', 'in', f'B{i}', 'in', f'C{i}') for i in range(20)]
        R._RC['allc'] = L; PRS = {(c[0], c[2]) for c in L} | {(c[2], c[4]) for c in L}
        b1 = ['W'] * 10 + [c[2] for c in L[10:]]                              # the greedy bridge wrong on half
        def fake_greedy(model, prompts, sl, n=60, lp=False):
            out = []
            for p in prompts:
                h = p.decode().split(' ')[0]; out.append(('C' + h[1:]) if h.startswith('B') else 'Q')
            return out
        def fake_lp(model, pairs, sl, bs=64):
            return np.array([-0.5 if (p.decode().startswith('A') and a.decode()[0] == 'B') or a.decode()[0] == 'C' else -3.0 for p, a in pairs])
        g0, c0 = R._greedy_batch, R._cont_lp; R._greedy_batch, R._cont_lp = fake_greedy, fake_lp
        try: t = R._step_marginal(None, SimpleNamespace(inf_rchain_beam=3), L, 0, b1, True, PRS, {}, set())
        finally: R._greedy_batch, R._cont_lp = g0, c0
        self.assertIn('MARGINAL OVER BRIDGES', t); self.assertIn('C right 1.00', t); self.assertIn('own bridge only, rescored 0.50', t)

    def test_off_by_default_and_hooked(self):
        from platypus.config import Config
        c = Config(); self.assertEqual(int(c.inf_rchain_gates), 0); self.assertEqual(int(c.inf_rchain_beam), 0); self.assertEqual(int(c.inf_rti_loop_mdl), 0)
        src = open(os.path.join(ROOT, 'platypus', 'inference', 'realchain.py')).read()
        self.assertIn("_step_gates(L, b1, c2", src); self.assertIn("_step_marginal(model, cfg, L, sl, b1", src)


@unittest.skipUnless(HAVE, 'needs torch')
class LoopMDL(unittest.TestCase):
    def test_mdl_tiers_and_true_no_learning(self):
        from types import SimpleNamespace
        from platypus.inference import premises as P
        sys.path.insert(0, os.path.join(ROOT, 'tests')); import test_kra197 as T7
        NI, G, LAB, RD = T7.RTILoop()._world(); out = io.StringIO()
        with redirect_stdout(out): P._rti_loop(SimpleNamespace(seed=0, inf_rti_loop_sleeps=4, inf_rti_loop_promote=50, inf_rti_loop_max=400000, inf_rti_loop_mdl=1), 0, NI, G, LAB, RD)
        v = out.getvalue(); self.assertNotIn('unavailable', v); self.assertNotIn('{', v)
        self.assertEqual(v.count('sleep 4/4'), 5); self.assertIn('MDL TIER 2 (fixed MDL threshold)', v); self.assertIn('TIER 3 (MDL + two-hop, fixed)', v)
        nl = [ln for ln in v.splitlines() if 'NO LEARNING' in ln and 'sleep' in ln]; lo = [ln for ln in v.splitlines() if 'LEARN ONCE' in ln and 'sleep' in ln]
        self.assertEqual(len(nl), 4); self.assertEqual(len(lo), 4)
        import re
        n2 = [int(re.search(r'MDL TIER 2 \(fixed MDL threshold\) (\d+)', ln).group(1)) for ln in nl]
        self.assertEqual(n2, sorted(n2))                                         # the fixed-threshold tier only grows


if __name__ == '__main__':
    unittest.main()
