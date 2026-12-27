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
        self.assertIn('TRUNK VARIANCE/COVARIANCE | visit 3', buf.getvalue()); self.assertIn('effective rank', buf.getvalue())

    def test_off_by_default_and_hooked(self):
        from platypus.config import Config
        self.assertEqual(float(Config().inf_trunk_vc), 0.0)
        src = open(os.path.join(ROOT, 'platypus', 'train.py')).read()
        self.assertIn("span_vc(h_[:x.shape[0]],cfg,step)", src); self.assertIn('tvc_report(', src)


if __name__ == '__main__':
    unittest.main()
