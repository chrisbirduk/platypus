"""kra197: referent JEPA in the trunk (inference.trunk_vc.ref_jepa) and the closed-loop readout (inference.premises._rti_loop)."""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import torch
    HAVE = True
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, 'needs torch')
class RefJEPA(unittest.TestCase):
    def _m(self):
        class M(torch.nn.Module):
            def __init__(s): super().__init__(); s.e = torch.nn.Embedding(256, 32); s.g = torch.nn.GRU(32, 32, batch_first=True)
            def features(s, x, route=None, nstat=None): return s.g(s.e(x))[0]
        return M()

    def _x(self, B=16, T=96, seed=0):
        import random
        r = random.Random(seed); rows = []
        for b in range(B):
            nm = ''.join(r.choice('BCDFGKLMNPRST') + r.choice('aeiou') for _ in range(4))     # a name repeated in its row, different per row
            s = f"{nm} met the others. Then {nm} left early and the rest stayed for a while longer. "
            rows.append(list(s.encode())[:T] + [32] * max(0, T - len(s)))
        return torch.tensor(rows)

    def test_pairs_find_the_row_repeat(self):
        import random, numpy as np
        from platypus.inference import trunk_vc as T
        x = self._x(); pr = T._ref_pairs(x.numpy().astype(np.uint8), 4, 8, 4, random.Random(0))
        for b, p in enumerate(pr):
            self.assertIsNotNone(p); i, j = p
            self.assertEqual(bytes(x[b, i:i + 8].tolist()), bytes(x[b, j:j + 8].tolist())); self.assertGreaterEqual(j - i, 8)
            self.assertLess(i, 8)                                                # the rarest repeat across rows overlaps the row's own name
        none = T._ref_pairs(np.random.RandomState(0).randint(0, 256, (4, 64)).astype(np.uint8), 4, 8, 4, random.Random(0))
        self.assertTrue(all(p is None for p in none))                           # random bytes: no repeat, no term

    def test_loss_grad_head_step_report(self):
        from platypus.inference import trunk_vc as T
        class C: inf_trunk_ref_rows = 0.5; inf_trunk_ref_len = 8; inf_trunk_ref_gap = 4; inf_trunk_span_byte = 95; inf_trunk_ref_lr = 1e-3; seed = 0
        torch.manual_seed(0); m = self._m(); x = self._x(); T._REF.clear()
        l1 = T.ref_jepa(m, x, m.features(x), C(), 0)
        self.assertTrue(torch.isfinite(l1)); l1.backward(); self.assertGreater(float(m.e.weight.grad.abs().sum()), 0)
        w0 = T._REF['P'][0].weight.detach().clone(); T.ref_jepa(m, x, m.features(x), C(), 1)
        self.assertFalse(torch.equal(w0, T._REF['P'][0].weight.detach()))     # the head steps at the next call
        xr = torch.randint(0, 256, (16, 64)); self.assertIsNone(T.ref_jepa(m, xr, m.features(xr), C(), 2))
        buf = io.StringIO()
        with redirect_stdout(buf): T.ref_report(1, 0.05)
        self.assertIn('TRUNK REFERENT JEPA | visit 1', buf.getvalue()); self.assertNotIn('{', buf.getvalue())

    def test_off_by_default_and_hooked(self):
        from platypus.config import Config
        self.assertEqual(float(Config().inf_trunk_ref), 0.0)
        src = open(os.path.join(ROOT, 'platypus', 'train.py')).read()
        self.assertEqual(src.count('ref_jepa(model,x,'), 2); self.assertIn('ref_report(', src)


@unittest.skipUnless(HAVE, 'needs torch')
class RefBehave(unittest.TestCase):
    """kra197: behavioural minimal pairs - pairs flip who is meant with the subject string unchanged; the readout runs on a stub model"""
    def test_pairs_flip(self):
        from platypus.inference import trunk_vc as T
        P = T.ref_pairs(0, 5); self.assertEqual(len(P), 15)
        for kind, halves in P:
            (p0, o0, r0), (p1, o1, r1) = halves
            self.assertEqual(o0, r1); self.assertEqual(o1, r0); self.assertNotEqual(r0, r1)
            if kind != 'name': self.assertEqual(p0.split('. ')[-1], p1.split('. ')[-1])     # the same subject string in both halves
            self.assertNotIn("'", p0)

    def test_runs_on_stub(self):
        from types import SimpleNamespace
        from platypus.inference import trunk_vc as T
        class M(torch.nn.Module):
            def __init__(s): super().__init__(); s.e = torch.nn.Embedding(256, 16); s.g = torch.nn.GRU(16, 16, batch_first=True); s.o = torch.nn.Linear(16, 256)
            def forward(s, x, dom=0): return s.o(s.g(s.e(x))[0])
        m = M(); m.train(); buf = io.StringIO()
        with redirect_stdout(buf): res = T.ref_behave_report(m, SimpleNamespace(seed=0, inf_trunk_ref_behave_n=8), 0, 1)
        self.assertTrue(m.training); self.assertEqual(set(res), {'description', 'pronoun', 'name'})
        self.assertIn('BEHAVIOURAL MINIMAL PAIRS | visit 1', buf.getvalue()); self.assertNotIn('{', buf.getvalue())
        from platypus.config import Config
        self.assertEqual(int(Config().inf_trunk_ref_behave), 0)
        self.assertIn('ref_behave_report(model,cfg,dom_id', open(os.path.join(ROOT, 'platypus', 'train.py')).read())


if __name__ == '__main__':
    unittest.main()


class RTILoop(unittest.TestCase):
    """kra197: the closed-loop readout runs on the store's records, every arm prints, tiers and diversity readouts appear"""
    def _world(self, nd=400, seed=3):
        import numpy as np
        from scipy.sparse import csr_matrix
        rs = np.random.RandomState(seed); N = 300; names = [f'N{i}' for i in range(N)]; NI = {n: i for i, n in enumerate(names)}
        true = [(rs.randint(N), rs.randint(N)) for _ in range(250)]; LAB = {frozenset((names[a], names[b])) for a, b in true if a != b}
        RD = []
        for d in range(nd):
            for _ in range(6):
                if rs.rand() < 0.5: a, b = true[rs.randint(len(true))]; gp = rs.randint(1, 6)
                else: a, b = rs.randint(N), rs.randint(N); gp = rs.randint(1, 13)
                if a != b: RD.append((d, names[a], names[b], 'is in', 'in', int(gp), False, 'x'))
        G = csr_matrix((np.ones(800, np.float32), (rs.randint(0, N, 800), rs.randint(0, N, 800))), shape=(N, N)); G = (G + G.T).tocsr()
        return NI, G, LAB, RD

    def test_runs_all_arms(self):
        from types import SimpleNamespace
        from platypus.inference import premises as P
        NI, G, LAB, RD = self._world(); out = io.StringIO()
        with redirect_stdout(out): P._rti_loop(SimpleNamespace(seed=0, inf_rti_loop_sleeps=4, inf_rti_loop_promote=50, inf_rti_loop_max=400000), 0, NI, G, LAB, RD)
        v = out.getvalue()
        for arm in ('NO LEARNING', 'GUARDED', 'SELF-TRAIN ', 'SELF-TRAIN + DIVERSITY GUARD'): self.assertIn(arm, v)
        self.assertEqual(v.count('sleep 4/4'), 4); self.assertIn('TIER 2', v); self.assertIn('2+ correct partners kept', v); self.assertIn('done', v)
        self.assertNotIn('unavailable', v); self.assertNotIn('{', v)

    def test_sampled_and_hooked(self):
        from types import SimpleNamespace
        from platypus.inference import premises as P
        from platypus.config import Config
        self.assertEqual(int(Config().inf_rti_loop), 0)
        NI, G, LAB, RD = self._world(); out = io.StringIO()
        with redirect_stdout(out): P._rti_loop(SimpleNamespace(seed=0, inf_rti_loop_sleeps=3, inf_rti_loop_promote=50, inf_rti_loop_max=500), 0, NI, G, LAB, RD)
        self.assertIn('scored)', out.getvalue()); self.assertNotIn('unavailable', out.getvalue())
        src = open(os.path.join(ROOT, 'platypus', 'inference', 'premises.py')).read(); self.assertIn("_rti_loop(cfg, vis, NI, G, LAB, RD)", src)
