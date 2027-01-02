"""kra209 / kra209b: sharp read beside the delta-rule read (mix_sharp_blocks) - its own small projections, a softmax over a bounded
window of earlier positions, added to the state read through an output projection that starts at zero."""
import platypus  # noqa: F401
import pytest
import torch
from platypus.config import Config


def _cfg(**kw):
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024
    for k, v in kw.items(): setattr(c, k, v)
    return c


def test_off_by_default():
    c = Config()
    assert tuple(c.mix_sharp_blocks) == () and int(c.mix_sharp_window) == 256 and int(c.mix_sharp_dim) == 256 and int(c.mix_sharp_heads) == 4


@pytest.mark.parametrize('mq', [False, True])
def test_trunk_unchanged_at_init(mq):
    from platypus.model import Model
    c0 = _cfg(mix_query=mq); c1 = _cfg(mix_query=mq, mix_sharp_blocks=(1,), mix_sharp_window=16, mix_sharp_dim=32, mix_sharp_heads=2)
    torch.manual_seed(2); m0 = Model(c0); torch.manual_seed(2); m1 = Model(c1)
    m1.load_state_dict(m0.state_dict(), strict=False); m0.eval(); m1.eval()
    x = torch.randint(0, 256, (2, 48))
    with torch.no_grad(): assert torch.allclose(m0.features(x), m1.features(x), atol=1e-5)
    names = [n for n, _ in m1.named_parameters()]
    assert 'blocks.1.sh_o.weight' in names and not any(n.startswith('blocks.0.sh_') for n in names)
    assert tuple(m1.blocks[1].sh_q.weight.shape) == (32, 64) and tuple(m1.blocks[1].sh_o.weight.shape) == (m1.blocks[1].d_state, 32)


def test_output_learns_and_read_is_causal():
    from platypus.model import Model
    torch.manual_seed(3); m = Model(_cfg(mix_query=True, mix_sharp_blocks=(0, 1), mix_sharp_window=16, mix_sharp_dim=32, mix_sharp_heads=2)); m.train()
    x = torch.randint(0, 256, (2, 40))
    m.features(x).pow(2).mean().backward()
    g = m.blocks[1].sh_o.weight.grad
    assert g is not None and float(g.abs().sum()) > 0                     # the zero output projection receives a gradient
    with torch.no_grad():
        for b in m.blocks: b.sh_o.weight.normal_(0, 0.2)
    m.eval(); x2 = x.clone(); x2[:, 30:] = torch.randint(0, 256, (2, 10))
    with torch.no_grad(): f1 = m.features(x); f2 = m.features(x2)
    assert torch.allclose(f1[:, :30], f2[:, :30], atol=1e-5)              # causal
    assert not torch.allclose(f1[:, 30:], f2[:, 30:], atol=1e-3)


def test_window_bounds_the_read():
    """the sharp read at position t sees only positions t-W .. t-1: changing a byte more than W before t leaves it unchanged"""
    from platypus.layers import _local_attn
    torch.manual_seed(4); B, T, C, W = 1, 40, 8, 8
    k = torch.randn(B, T, C); v = torch.randn(B, T, C); q = torch.randn(B, T, C)
    sc = torch.full((1,), 2.0); rel = torch.zeros(1, W)
    o1 = _local_attn(k, v, 1, B, T, sc, rel, W, q=q)
    k2 = k.clone(); v2 = v.clone(); k2[:, 5] += 3.0; v2[:, 5] += 3.0
    o2 = _local_attn(k2, v2, 1, B, T, sc, rel, W, q=q)
    assert torch.allclose(o1[:, 5 + W + 1:], o2[:, 5 + W + 1:], atol=1e-6)
    assert not torch.allclose(o1[:, 6:5 + W + 1], o2[:, 6:5 + W + 1], atol=1e-4)


def test_short_rows_use_a_short_window_with_the_same_answer():
    """kra209 GPU out of memory: rows shorter than the window were padded to it. A window of min(W, T) gives the same read."""
    from platypus.layers import _local_attn
    torch.manual_seed(5); B, T, H, D, W = 3, 20, 2, 16, 64
    k = torch.randn(B, T, D); v = torch.randn(B, T, D); q = torch.randn(B, T, D)
    sc = torch.full((H,), 2.0); rel = torch.randn(H, W) * 0.3
    full = _local_attn(k, v, H, B, T, sc, rel, W, q=q); short = _local_attn(k, v, H, B, T, sc, rel[:, :T], T, q=q)
    assert torch.allclose(full, short, atol=1e-5)


def test_row_groups_give_the_same_read():
    from platypus.layers import DeltaBlock, _sharp_read, _QCHUNK
    c = _cfg(mix_sharp_window=32, mix_sharp_dim=32, mix_sharp_heads=2)
    torch.manual_seed(6); b = DeltaBlock(64, 64); b.setup_mixer(c); b.setup_sharp(c)
    h = torch.randn(7, 30, 64); old = _QCHUNK['mb']
    try:
        _QCHUNK['mb'] = 0; a = _sharp_read(b, h, 7, 30)                     # one group
        _QCHUNK['mb'] = 1e-3; g = _sharp_read(b, h, 7, 30)                  # one row per group
    finally: _QCHUNK['mb'] = old
    assert torch.allclose(a, g, atol=1e-6)


def test_trunk_binding_readout_reports_the_sharp_read(capsys):
    from platypus.model import Model
    from platypus.inference import trunk_vc as TV
    c = _cfg(mix_query=True, mix_sharp_blocks=(1,), mix_sharp_window=32, mix_sharp_dim=32, mix_sharp_heads=2); c.inf_trunk_ref_behave_n = 12
    torch.manual_seed(5); m = Model(c)
    TV.ref_bind_report(m, c, 0, 1)
    out = [l for l in capsys.readouterr().out.splitlines() if 'TRUNK BINDING' in l][0]
    b1, b2 = out.split('block 2:')
    assert 'sharp read flatness' in b2 and 'sharp read flatness' not in b1
    assert '(size against the delta read 0.00)' in b2


def _sblock(mk=0, seed=0, mq=False, W=8):
    from platypus.layers import DeltaBlock
    c = Config()
    for k, v in dict(mix_heads=4, mix_conv=mk, mix_query=mq, mix_beta_tok=True, mix_head_dim=0, mix_beta_max=2.0, dp_steps=1,
                     mix_decay=True, mix_decay_bias=-8.0, mix_sharp_window=W, mix_sharp_dim=16, mix_sharp_heads=2).items():
        setattr(c, k, v)
    torch.manual_seed(seed); b = DeltaBlock(32, 32); b.setup_mixer(c); b.setup_sharp(c); b.eval()
    with torch.no_grad(): b.sh_o.weight.normal_(0, 0.3); b.sh_rel.add_(torch.randn_like(b.sh_rel) * 0.2); b.sh_scale.add_(0.3)
    return b


def _parallel(b, x):
    import torch.nn.functional as F
    B, T, _ = x.shape; hl = b.ln(x); out = b.mix(hl, x, B, T)
    g = b.gate(hl if getattr(b, 'gate_ln', False) else x); x1 = x + b.Wout(out * F.silu(g))
    return x1 + b.mlp_out(F.gelu(b.mlp_in(b.norm(x1))))


def test_recurrent_sampler_matches_parallel_with_the_sharp_read():
    """dreams are generated by the recurrent sampler: it must compute the same sharp read as training (ring of the last W positions)"""
    from platypus.sampler import _rec_step
    for mk in (0, 4):
        b = _sblock(mk=mk, seed=3)
        with torch.no_grad():
            x = torch.randn(2, 21, 32); p = _parallel(b, x); st = {}
            r = torch.cat([_rec_step(b, x[:, t:t + 1], st) for t in range(21)], 1)
        assert torch.allclose(p, r, atol=1e-4), (mk, (p - r).abs().max())
        assert 'sharp' in st and int(st['sharp']['n']) == 21


def test_sampler_ring_is_small_and_graph_path_declines():
    """the ring holds the sharp read's own small keys (not the state width) and, with the windowed sampler, only its window"""
    from platypus.sampler import _rec_step, _rsg_supported, _SAMP
    import types
    b = _sblock(mk=4, seed=4, mq=True, W=64)
    w0 = _SAMP['W']; _SAMP['W'] = 16
    try:
        with torch.no_grad():
            st = {}; x = torch.randn(2, 6, 32)
            for t in range(6): y = _rec_step(b, x[:, t:t + 1], st)
        assert torch.isfinite(y).all()
        assert tuple(st['sharp']['K'].shape) == (2 * 2, 16, 8)            # rows x heads, window 16 (not 64), head width 16 / 2
        TT = types.SimpleNamespace(model=types.SimpleNamespace(pre_rec=None), cnt=None)
        assert 'sharp' in _rsg_supported(TT, [b], [st], 0)
    finally: _SAMP['W'] = w0
