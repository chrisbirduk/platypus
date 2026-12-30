"""30 Dec kra202 RECURRENT QUERY CONTEXT: a small recurrent layer between the byte embedding and the first delta-rule block.

Why: the 30 Dec binding diagnosis (local toy, both write forms) found that the fast-weight memory retrieves an entity by surface
match - the query at an object position finds the subject's own earlier entry - and that nothing in the query says which role is
wanted. Wider key convolutions (3, 9, 15 bytes), a wider state and name-shape diversity did not help. A recurrent layer before the
fast-weight layers did: the pronoun was used to pick the referent 0.77 / 0.68 of the time (seeds 3 / 4) against 0.47-0.49 for every
baseline, and the standard copy rate fell to 0.59 / 0.47 from 0.65-0.72.

Kinds (cfg.pre_rec):
  ''      off (default): the trunk is unchanged
  'gru'   LayerNorm -> GRU -> linear; the GRU is the form tested on both seeds
  'scan'  LayerNorm -> gated linear scan S_t = a_t S_t-1 + (1 - a_t) u_t -> linear; no nonlinearity inside the recurrence, so it
          runs as a chunked parallel scan (float32, chunk 16)
The output projection starts at zero, so at initialisation the trunk computes exactly what it computed without the layer.
The layer reads each training sequence from its start (no state carried across chunks), as in the toy.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

_CH = 16          # scan chunk length
_AMIN = 0.05      # smallest decay (keeps exp(-cumsum log a) inside float32 within one chunk)


def gated_scan(a, u, chunk=_CH):
    """S_t = a_t * S_{t-1} + (1 - a_t) * u_t with S_{-1} = 0, for a, u of shape (B, T, D); float32; chunked closed form."""
    a = a.float().clamp(_AMIN, 1.0); b = (1.0 - a) * u.float()
    B, T, D = a.shape; S0 = a.new_zeros(B, D); out = []
    for t0 in range(0, T, chunk):
        ac = a[:, t0:t0 + chunk]; bc = b[:, t0:t0 + chunk]
        L = torch.cumsum(torch.log(ac), 1)                        # log prod_{i<=t} a_i within the chunk (<= 0)
        S = torch.exp(L) * (S0[:, None] + torch.cumsum(torch.exp(-L) * bc, 1))
        out.append(S); S0 = S[:, -1]
    return torch.cat(out, 1)


class PreRec(nn.Module):
    def __init__(s, d, kind='gru', bias=2.0):
        super().__init__(); s.kind = kind; s.ln = nn.LayerNorm(d)
        if kind == 'gru': s.rnn = nn.GRU(d, d, batch_first=True)
        elif kind == 'scan': s.wa = nn.Linear(d, d); s.wu = nn.Linear(d, d); nn.init.constant_(s.wa.bias, float(bias))
        else: raise ValueError(f"pre_rec: unknown kind {kind!r} (use '', 'gru' or 'scan')")
        s.out = nn.Linear(d, d); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)

    def forward(s, h):
        z = s.ln(h.float())
        if s.kind == 'gru':
            s.rnn.training = True                  # kra202 fix: the GRU has no dropout, so train and eval modes compute the same thing; cuDNN refuses
            r = s.rnn(z)[0]                        #   an RNN backward in eval mode (GPU seed 5: the wake distillation step backpropagates in eval)
        else: r = gated_scan(torch.sigmoid(s.wa(z)), s.wu(z))
        return s.out(r).to(h.dtype)

    def step(s, e, st=None):
        """one byte (B, 1, d) of the recurrent samplers: -> (output (B, 1, d), state). Equal to forward over the whole sequence."""
        z = s.ln(e.float())
        if s.kind == 'gru':
            s.rnn.training = True; r, hN = s.rnn(z, st); return s.out(r).to(e.dtype), hN
        a = torch.sigmoid(s.wa(z)).clamp(_AMIN, 1.0); u = s.wu(z); S0 = torch.zeros_like(u[:, 0]) if st is None else st
        S = a[:, 0] * S0 + (1.0 - a[:, 0]) * u[:, 0]; return s.out(S[:, None]).to(e.dtype), S


def pre_rec_init(model, cfg):
    k_ = str(getattr(cfg, 'pre_rec', '') or '')
    if k_: model.pre_rec = PreRec(cfg.d_model, k_, float(getattr(cfg, 'pre_rec_bias', 2.0)))
    else: model.pre_rec = None
