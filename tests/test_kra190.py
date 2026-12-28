"""kra190 trunk variance/covariance (inference.trunk_vc): finite term with gradient, collapse penalised, readout printed, off by default."""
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


class _C:
    inf_trunk_vc_span = 32


@unittest.skipUnless(HAVE, 'needs torch')
class TrunkVC(unittest.TestCase):
    def test_term_grad_collapse_readout(self):
        from platypus.inference import trunk_vc as T
        torch.manual_seed(0)
        h = torch.randn(16, 256, 64, requires_grad=True)
        v = T.span_vc(h.to(torch.bfloat16), _C(), 0)
        self.assertTrue(torch.isfinite(v)); v.backward(); self.assertGreater(float(h.grad.abs().sum()), 0)
        hc = (torch.randn(1, 1, 64) + 0.01 * torch.randn(16, 256, 64))   # near-collapsed states: the variance hinge is active
        self.assertGreater(float(T.span_vc(hc, _C(), 1)), float(T.span_vc(torch.randn(16, 256, 64) * 3, _C(), 1)))
        self.assertIsNone(T.span_vc(torch.randn(1, 40, 8), _C(), 0))      # too few spans: no term
        for sc in (1e-2, 1.0, 1e3):                                         # bounded and scale-free: [0, 2] at any scale
            v_ = float(T.span_vc(sc * torch.randn(16, 256, 64), _C(), 1)); self.assertLess(v_, 2.0 * 2 + 1e-6); self.assertGreaterEqual(v_, 0.0)
        hs = torch.randn(16, 256, 64, generator=torch.Generator().manual_seed(5))
        torch.manual_seed(7); v1 = float(T.span_vc(1e3 * hs, _C(), 1)); torch.manual_seed(7); v2 = float(T.span_vc(hs, _C(), 1))
        self.assertAlmostEqual(v1, v2, places=3)                            # the same spans at 1000x the scale: the same term
        buf = io.StringIO()
        with redirect_stdout(buf): T.tvc_report(3)
        self.assertIn('TRUNK VARIANCE/COVARIANCE | visit 3', buf.getvalue()); self.assertIn('effective rank', buf.getvalue()); self.assertNotIn('{', buf.getvalue())

    def test_off_by_default_and_hooked(self):
        from platypus.config import Config
        self.assertEqual(float(Config().inf_trunk_vc), 0.0)
        src = open(os.path.join(ROOT, 'platypus', 'train.py')).read()
        self.assertIn("span_vc(h_[:x.shape[0]],cfg,step)", src); self.assertIn('tvc_report(', src)


@unittest.skipUnless(HAVE, 'needs torch')
class FisherChunk(unittest.TestCase):
    def _stats(self, chunk, md):
        from platypus import protection as P
        torch.manual_seed(1); m = torch.nn.Linear(48, 40); x = torch.randn(6, 30, 48, requires_grad=True).to(torch.bfloat16).float().requires_grad_(True)
        acc, dacc = {}, {}
        P._KF.update({'on': True, 'acc': acc, 'dacc': dacc, 'nreal': 4, 'maxdim': md, 'no_a': False, 'dream': True, 'chunk': chunk, 'share': None, 'real_off': False, 'sketch': 0})
        try:
            out = m(x); P._kf_hook(m, (x,), out); out.pow(2).sum().backward()
        finally: P._KF['on'] = False; P._KF['dream'] = False; P._KF['chunk'] = 0
        e = acc[id(m)]; d = dacc[id(m)]
        return [e['A'], e['sA'], e['G'], d['A']], (e['nA'], e['nG'], d['n'])

    def test_same_statistics(self):
        for md in (64, 16):                                                   # full covariance and diagonal (wide input)
            a, na = self._stats(0, md); b, nb = self._stats(7, md)
            self.assertEqual(na, nb)
            for u, v in zip(a, b): self.assertTrue(torch.allclose(u, v, rtol=1e-5, atol=1e-4), (md, float((u - v).abs().max())))


@unittest.skipUnless(HAVE, 'needs torch')
class SpanJEPA(unittest.TestCase):
    def test_loss_grad_head_step_report(self):
        from platypus.inference import trunk_vc as T
        class M(torch.nn.Module):
            def __init__(s): super().__init__(); s.e = torch.nn.Embedding(256, 32); s.g = torch.nn.GRU(32, 32, batch_first=True)
            def features(s, x, route=None, nstat=None): return s.g(s.e(x))[0]
        class C: inf_trunk_span_rows = 0.25; inf_trunk_span_len = 8; inf_trunk_span_gap = 4; inf_trunk_span_byte = 95; inf_trunk_span_lr = 1e-3
        torch.manual_seed(0); m = M(); x = torch.randint(0, 256, (16, 64)); T._SPJ.clear()
        h = m.features(x); l1 = T.span_jepa(m, x, h, C(), 0)
        self.assertTrue(torch.isfinite(l1)); l1.backward()
        self.assertGreater(float(m.e.weight.grad.abs().sum()), 0)                # the masked pass trains the trunk
        w0 = T._SPJ['P'][0].weight.detach().clone()
        l2 = T.span_jepa(m, x, m.features(x), C(), 1)                           # the head steps at the next call
        self.assertFalse(torch.equal(w0, T._SPJ['P'][0].weight.detach()))
        self.assertIsNone(T.span_jepa(m, x[:, :10], m.features(x[:, :10]), C(), 2))   # too short: no term
        buf = io.StringIO()
        with redirect_stdout(buf): T.span_report(2, 0.3)
        self.assertIn('TRUNK SPAN JEPA | visit 2', buf.getvalue()); self.assertNotIn('{', buf.getvalue())

    def test_off_by_default(self):
        from platypus.config import Config
        self.assertEqual(float(Config().inf_trunk_span), 0.0)


if __name__ == '__main__':
    unittest.main()


class RTIBelief(unittest.TestCase):
    """kra193: the real-text belief path answers from the codes, never a recorded partner, with a label-free cut"""
    def test_runs_and_excludes_recorded(self):
        import numpy as np, io, contextlib
        from scipy.sparse import csr_matrix
        from types import SimpleNamespace
        from platypus.inference import premises as P
        rs = np.random.RandomState(0); N = 60; names = [f'N{i}' for i in range(N)]; NI = {n: i for i, n in enumerate(names)}
        U = rs.randn(N, 8).astype(np.float32); U /= np.linalg.norm(U, axis=1, keepdims=True)
        ia = rs.randint(0, N, 200); ib = rs.randint(0, N, 200); G = csr_matrix((np.ones(200, np.float32), (ia, ib)), shape=(N, N)); G = G + G.T
        RD = [(d, names[rs.randint(N)], names[rs.randint(N)], 'is in', 0, 2, 0, 'x') for d in range(80)]
        HD = np.array([d % 2 == 0 for d in range(80)]); LAB = {frozenset((names[i], names[i + 1])) for i in range(0, N - 1, 2)}
        W = {(names[i], names[i + 3]): dict(vis=0, truth=bool(i % 2)) for i in range(20)}
        cfg = SimpleNamespace(seed=0, inf_rti_belief_prec=0.05, inf_rti_belief_n=50)
        out = io.StringIO()
        with contextlib.redirect_stdout(out): P._rti_belief(cfg, 0, U, NI, G, LAB, RD, HD, W)
        txt = out.getvalue(); self.assertIn('REAL-TEXT BELIEF PATH', txt); self.assertIn('WRITTEN, right', txt); self.assertIn('NULL subjects', txt)

    def test_belief_states_split(self):
        import numpy as np, io, contextlib
        from scipy.sparse import csr_matrix
        from types import SimpleNamespace
        from platypus.inference import premises as P
        rs = np.random.RandomState(1); N = 50; names = [f'N{i}' for i in range(N)]; NI = {n: i for i, n in enumerate(names)}
        U = rs.randn(N, 8).astype(np.float32); U /= np.linalg.norm(U, axis=1, keepdims=True)
        G = csr_matrix((np.ones(100, np.float32), (rs.randint(0, N, 100), rs.randint(0, N, 100))), shape=(N, N)); G = G + G.T
        RD = [(d, names[rs.randint(N)], names[rs.randint(N)], 'is in', 0, 2, 0, 'x') for d in range(60)]; HD = np.array([d % 2 == 0 for d in range(60)])
        W = {(names[i], names[i + 2]): dict(vis=0, truth=bool(i % 2), state=('confirmed' if i < 10 else 'faded')) for i in range(20)}
        out = io.StringIO()
        with contextlib.redirect_stdout(out): P._rti_belief(SimpleNamespace(seed=0, inf_rti_belief_prec=0.05, inf_rti_belief_n=50, inf_mdl_keep=1), 0, U, NI, G, set(), RD, HD, W)
        self.assertIn('BELIEFS KEPT BY BITS', out.getvalue()); self.assertIn('FADED BY BITS', out.getvalue())


class SpanCriticalPeriod(unittest.TestCase):
    """kra195: the span JEPA weight is inf_trunk_span in visit 1, then inf_trunk_span_after"""
    def test_weight_by_visit(self):
        from types import SimpleNamespace
        from platypus.train import _tsj_w
        c = SimpleNamespace(inf_trunk_span=0.3, inf_trunk_span_after=0.1)
        self.assertAlmostEqual(_tsj_w(SimpleNamespace(_visit=0), c), 0.3); self.assertAlmostEqual(_tsj_w(SimpleNamespace(_visit=2), c), 0.1)
        self.assertAlmostEqual(_tsj_w(SimpleNamespace(_visit=3), SimpleNamespace(inf_trunk_span=0.3, inf_trunk_span_after=-1.0)), 0.3)


class RTIBeliefCand(unittest.TestCase):
    """kra196: the candidate belief path runs, answers on record when read elsewhere, else by resource allocation"""
    def test_runs(self):
        import numpy as np, io, contextlib
        from scipy.sparse import csr_matrix
        from types import SimpleNamespace
        from platypus.inference import premises as P
        rs = np.random.RandomState(2); N = 80; names = [f'N{i}' for i in range(N)]; NI = {n: i for i, n in enumerate(names)}
        U = rs.randn(N, 8).astype(np.float32); U /= np.linalg.norm(U, axis=1, keepdims=True)
        G = csr_matrix((np.ones(300, np.float32), (rs.randint(0, N, 300), rs.randint(0, N, 300))), shape=(N, N)); G = (G + G.T).tocsr()
        RD = [(d, names[rs.randint(N)], names[rs.randint(N)], 'is in', 0, 2, 0, 'x') for d in range(120)]; HD = np.array([d % 3 == 0 for d in range(120)])
        LAB = {frozenset((names[i], names[i + 1])) for i in range(0, N - 1, 2)}
        W = {(names[i], names[i + 3]): dict(vis=0, truth=bool(i % 2)) for i in range(30)}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            P._rti_belief(SimpleNamespace(seed=0, inf_rti_belief_prec=0.5, inf_rti_belief_n=50, inf_rti_belief_nullq=0.05, inf_rti_belief_cand=1), 0, U, NI, G, LAB, RD, HD, W)
        self.assertIn('BELIEF PATH, CANDIDATES', out.getvalue()); self.assertNotIn('unavailable', out.getvalue())
