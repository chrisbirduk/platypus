"""3 Dec 2026 kra70 HYBRID TRUNK: the sliding-window attention block with a separate query (lattn_query)."""
import platypus  # noqa: F401  (links the late module names)
import torch
import torch.nn.functional as F
from platypus.config import Config
from platypus.layers import DeltaBlock, _local_attn
from platypus.sampler import _rec_step


def _cfg(q, W=16, mk=0):
    c = Config()
    for k, v in dict(mix_heads=4, mix_conv=mk, mix_query=False, mix_beta_tok=True, mix_head_dim=0, mix_beta_max=2.0, dp_steps=1,
                     mix_decay=True, mix_decay_bias=-8.0, lattn_window=W, lattn_query=q).items():
        setattr(c, k, v)
    return c


def _block(q, W=16, mk=0, seed=0):
    torch.manual_seed(seed); b = DeltaBlock(32, 32); c = _cfg(q, W, mk); b.setup_mixer(c); b.setup_lattn(c); b.eval(); return b


def test_query_starts_as_tied():
    a = _block(0); b = _block(1)
    b.load_state_dict({**a.state_dict(), 'Wq.weight': a.Wk.weight.data.clone()}, strict=False)
    h = torch.randn(2, 40, 32)
    with torch.no_grad(): oa = a.mix(h, h, 2, 40); ob = b.mix(h, h, 2, 40)
    assert torch.allclose(oa, ob, atol=1e-6)


def test_query_changes_output_once_trained():
    b = _block(1)
    with torch.no_grad(): b.Wq.weight.add_(torch.randn_like(b.Wq.weight) * 0.5)
    a = _block(0); a.load_state_dict({k: v for k, v in b.state_dict().items() if k != 'Wq.weight'}, strict=False)
    h = torch.randn(2, 40, 32)
    with torch.no_grad(): assert not torch.allclose(a.mix(h, h, 2, 40), b.mix(h, h, 2, 40), atol=1e-4)


def test_run_mask_zero_is_no_mask():
    torch.manual_seed(1); B, T, C, mh = 2, 37, 32, 4
    k, v, q = torch.randn(B, T, C), torch.randn(B, T, C), torch.randn(B, T, C)
    sc = torch.zeros(mh); rel = torch.randn(mh, 16) * 0.1
    o0 = _local_attn(k, v, mh, B, T, sc, rel, 16, q=q)
    o1 = _local_attn(k, v, mh, B, T, sc, rel, 16, q=q, sg=torch.zeros(B, T, dtype=torch.long))
    assert torch.allclose(o0, o1, atol=1e-6)


def test_run_mask_blocks_earlier_keys():
    torch.manual_seed(2); B, T, C, mh = 1, 32, 32, 4
    k, v, q = torch.randn(B, T, C), torch.randn(B, T, C), torch.randn(B, T, C)
    sc = torch.zeros(mh); rel = torch.zeros(mh, 16)
    sg = torch.zeros(B, T, dtype=torch.long); sg[:, 20:] = 20                  # a run starts at 20
    o = _local_attn(k, v, mh, B, T, sc, rel, 16, q=q, sg=sg)
    v2 = v.clone(); v2[:, :20] += 5.0                                         # changing values before the run start
    o2 = _local_attn(k, v2, mh, B, T, sc, rel, 16, q=q, sg=sg)
    assert torch.allclose(o[:, 21:], o2[:, 21:], atol=1e-6)                   # leaves positions inside the run unchanged
    assert not torch.allclose(o[:, 5:20], o2[:, 5:20], atol=1e-3)


def _parallel(b, x):
    B, T, _ = x.shape; hl = b.ln(x); out = b.mix(hl, x, B, T)
    g = b.gate(hl if getattr(b, 'gate_ln', False) else x); x1 = x + b.Wout(out * F.silu(g))
    return x1 + b.mlp_out(F.gelu(b.mlp_in(b.norm(x1))))


def test_recurrent_matches_parallel():
    for mk in (0, 4):
        b = _block(1, W=8, mk=mk, seed=3)
        with torch.no_grad():
            b.Wq.weight.add_(torch.randn_like(b.Wq.weight) * 0.5); b.la_rel.add_(torch.randn_like(b.la_rel) * 0.2)
            if mk: b.conv_q.add_(torch.randn_like(b.conv_q) * 0.3); b.conv_k.add_(torch.randn_like(b.conv_k) * 0.3)
            x = torch.randn(2, 21, 32); p = _parallel(b, x); st = {}
            r = torch.cat([_rec_step(b, x[:, t:t + 1], st) for t in range(21)], 1)
        assert torch.allclose(p, r, atol=1e-4), (mk, (p - r).abs().max())


def test_graph_step_matches_eager_bit_for_bit():
    from platypus.sampler import _rec_step_ip
    b = _block(1, W=8, mk=0, seed=4)
    with torch.no_grad():
        b.Wq.weight.add_(torch.randn_like(b.Wq.weight) * 0.5); b.la_rel.add_(torch.randn_like(b.la_rel) * 0.2)
        x = torch.randn(3, 13, 32); st = {}
        for t in range(5): _rec_step(b, x[:, t:t + 1], st)                   # eager warm-up creates the ring
        g = {k: v.clone() for k, v in st.items()}; tb = torch.full((1,), 5, dtype=torch.long)
        for t in range(5, 13):
            e = _rec_step(b, x[:, t:t + 1], st); r = _rec_step_ip(b, x[:, t:t + 1], g, tb); tb.add_(1)
            assert torch.equal(e, r)
        for k in st: assert torch.equal(st[k], g[k])
