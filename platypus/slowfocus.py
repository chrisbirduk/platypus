"""31 Dec kra206h HIERARCHICAL FOCUS: a slow, self-supervised level that feeds every trunk memory query.

Why (local toy, the faithful entity documents, 31 Dec): name copying comes from the QUERY - the two people's keys are separable, yet the
query at the object byte fetches the name just repeated (routing at chance; on the GPU, kra205b visit 1, blocks 2 and 3 route 0.29-0.31, i.e.
they fetch the copy source). Forcing keys apart, pulling queries to keys, and flat focus states trained to route all failed (the model
switched the focus term off, or became indifferent). A SLOW level trained only by its own JEPA prediction (its state 16 bytes ahead,
stop-gradient target) and the language-modelling loss was the first the model kept (scale 0.39 / 0.50): seed 3 recency copying 0.69 -> 0.57,
repetition copying 0.70 -> 0.61, pronoun use kept (0.79), held-out bits 0.317 -> 0.309, one layer routing 0.63; seed 4 replicated the kept
scale and a routing layer (0.66).

The level: s_t = (1 - u_t) s_{t-1} + u_t W h_t with a learned gate u_t (bias -3: about 5 pct of bytes at the start; where it fires is learned,
no separator rule). Each delta-rule block with a separate query adds P_l s_t to its query; P_l starts at ZERO, so at initialisation the trunk
computes exactly what it computed without the level. Its training signal: smooth L1 between a predictor of s_t and the layer-normed s_{t+H}
(stop-gradient), plus a variance floor; weight cfg.focus_slow_w. No labels, no name or word lists.
The level reads each training sequence from its start (no state carried across chunks), as in the toy. The recurrent samplers read the
memory with the key, not the query (as before), so the level does not enter them.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from platypus.prerec import gated_scan

_FOCUS = {'z': None}          # the current forward's slow state (B, T, d), read by the blocks' query path; None outside model.forward


class SlowFocus(nn.Module):
    def __init__(s, d, bias=-3.0, horizon=16):
        super().__init__(); s.H = int(horizon); s.ln = nn.LayerNorm(d)
        s.hu = nn.Linear(d, 1); nn.init.constant_(s.hu.bias, float(bias)); s.hw = nn.Linear(d, d)
        s.hp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        s.stat = {'n': 0, 'u': 0.0, 'j': 0.0}

    def forward(s, h):
        z = s.ln(h.float()); u = torch.sigmoid(s.hu(z)); w = s.hw(z)
        fs = gated_scan((1.0 - u).expand_as(w), w)                     # S_t = (1 - u_t) S_{t-1} + u_t w_t
        if s.training: s.stat['n'] += 1; s.stat['u'] += float(u.detach().mean())
        return fs

    def jepa(s, fs):
        """the slow level's self-supervised loss on (real rows of) one forward's states"""
        H = s.H
        if fs is None or fs.dim() != 3 or fs.shape[1] <= H + 1: return None
        zp = s.hp(fs[:, :-H]); zt = fs[:, H:].detach()
        l = F.smooth_l1_loss(F.layer_norm(zp, zp.shape[-1:]), F.layer_norm(zt, zt.shape[-1:]))
        sd = fs.reshape(-1, fs.shape[-1]).std(0); l = l + 0.1 * F.relu(1.0 - sd).mean()     # variance floor (anti-collapse)
        s.stat['j'] += float(l.detach()); return l

    def report(s, vis, blocks):
        n = max(1, s.stat['n']); pn = [float(b.fq.weight.detach().norm()) for b in blocks if getattr(b, 'fq', None) is not None]
        msg = (f"  [HIERARCHICAL FOCUS | visit {vis}] (kra206h) slow gate fires {s.stat['u'] / n:.4f} of bytes (mean gate) | slow JEPA loss "
               f"{s.stat['j'] / n:.4f} | query projection norm per block " + ' / '.join(f'{v:.3f}' for v in pn) + " (0 = unused)")
        s.stat.update(n=0, u=0.0, j=0.0); return msg


def focus_init(model, cfg):
    if int(getattr(cfg, 'focus_slow', 0) or 0):
        model.slow_focus = SlowFocus(cfg.d_model, float(getattr(cfg, 'focus_slow_bias', -3.0)), int(getattr(cfg, 'focus_slow_h', 16)))
        for b in model.blocks:
            if getattr(b, 'mq', False) and not getattr(b, 'lattn', False) and not getattr(b, 'loc', False):
                dev = b.Wk.weight.device; b.fq = nn.Linear(cfg.d_model, b.d_state, bias=False).to(dev); nn.init.zeros_(b.fq.weight)
    else: model.slow_focus = None
