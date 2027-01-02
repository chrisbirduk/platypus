"""kra210: differential sharp read (mix_sharp_diff), bias-like parameters off Muon (muon_skip_bias), padded who-is-who readout."""
import platypus  # noqa: F401
import pytest
import torch
import torch.nn.functional as F
from platypus.config import Config


def test_switches_off_by_default():
    c = Config(); assert int(c.mix_sharp_diff) == 0 and int(c.muon_skip_bias) == 0 and int(c.inf_trunk_ref_pad) == 0


def _model(**kw):
    from platypus.model import Model
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024
    for k, v in kw.items(): setattr(c, k, v)
    torch.manual_seed(2); return Model(c), c


def test_trunk_unchanged_at_init():
    m0, _ = _model(mix_query=True, mix_sharp_blocks=(1,), mix_sharp_window=16, mix_sharp_dim=32, mix_sharp_heads=2)
    m1, _ = _model(mix_query=True, mix_sharp_blocks=(1,), mix_sharp_window=16, mix_sharp_dim=32, mix_sharp_heads=2, mix_sharp_diff=1)
    m1.load_state_dict(m0.state_dict(), strict=False); m0.eval(); m1.eval(); x = torch.randint(0, 256, (2, 40))
    with torch.no_grad(): assert torch.allclose(m0.features(x), m1.features(x), atol=1e-5)
    b = m1.blocks[1]; assert b.sh_lam.weight.abs().sum() == 0 and abs(float(torch.sigmoid(b.sh_lam.bias[0])) - 0.198) < 0.01


def test_second_read_learns_and_is_causal():
    m, c = _model(mix_query=True, mix_sharp_blocks=(1,), mix_sharp_window=16, mix_sharp_dim=32, mix_sharp_heads=2, mix_sharp_diff=1)
    b = m.blocks[1]
    with torch.no_grad(): b.sh_o.weight.normal_(0, 0.2); b.sh_lam.bias.fill_(0.5)
    m.train(); x = torch.randint(0, 256, (2, 40)); m.features(x).pow(2).mean().backward()
    for p in (b.sh_q2.weight, b.sh_k2.weight, b.sh_lam.weight, b.sh_scale2):
        assert p.grad is not None and float(p.grad.abs().sum()) > 0
    m.eval(); x2 = x.clone(); x2[:, 30:] = torch.randint(0, 256, (2, 10))
    with torch.no_grad(): f1 = m.features(x); f2 = m.features(x2)
    assert torch.allclose(f1[:, :30], f2[:, :30], atol=1e-5) and not torch.allclose(f1[:, 30:], f2[:, 30:], atol=1e-3)


def test_row_groups_same_read_with_the_second_softmax():
    from platypus.layers import DeltaBlock, _sharp_read, _QCHUNK
    c = Config(); c.mix_sharp_window = 32; c.mix_sharp_dim = 32; c.mix_sharp_heads = 2; c.mix_sharp_diff = 1
    torch.manual_seed(6); b = DeltaBlock(64, 64); b.setup_mixer(c); b.setup_sharp(c)
    with torch.no_grad(): b.sh_lam.bias.fill_(0.3)
    h = torch.randn(5, 30, 64); old = _QCHUNK['mb']
    try:
        _QCHUNK['mb'] = 0; a = _sharp_read(b, h, 5, 30)
        _QCHUNK['mb'] = 1e-3; g = _sharp_read(b, h, 5, 30)
    finally: _QCHUNK['mb'] = old
    assert torch.allclose(a, g, atol=1e-6)


def _dblock(mk=0, mq=False, seed=0, W=8):
    from platypus.layers import DeltaBlock
    c = Config()
    for k, v in dict(mix_heads=4, mix_conv=mk, mix_query=mq, mix_beta_tok=True, mix_head_dim=0, mix_beta_max=2.0, dp_steps=1, mix_decay=True,
                     mix_decay_bias=-8.0, mix_sharp_window=W, mix_sharp_dim=16, mix_sharp_heads=2, mix_sharp_diff=1).items():
        setattr(c, k, v)
    torch.manual_seed(seed); b = DeltaBlock(32, 32); b.setup_mixer(c); b.setup_sharp(c); b.eval()
    with torch.no_grad():
        b.sh_o.weight.normal_(0, 0.3); b.sh_lam.weight.normal_(0, 0.2); b.sh_rel2.add_(torch.randn_like(b.sh_rel2) * 0.2)
        if mq: b.Wq.weight.add_(torch.randn_like(b.Wq.weight) * 0.5)
    return b


def _parallel(b, x):
    B, T, _ = x.shape; hl = b.ln(x); out = b.mix(hl, x, B, T)
    g = b.gate(hl if getattr(b, 'gate_ln', False) else x); x1 = x + b.Wout(out * F.silu(g))
    return x1 + b.mlp_out(F.gelu(b.mlp_in(b.norm(x1))))


@pytest.mark.parametrize('mk,mq', [(0, False), (4, False), (4, True)])
def test_sampler_matches_parallel_with_the_differential_read(mk, mq):
    from platypus.sampler import _rec_step, _SAMP
    b = _dblock(mk=mk, mq=mq, seed=3); s0 = dict(_SAMP); _SAMP['q'] = True; _SAMP['W'] = 0
    try:
        with torch.no_grad():
            x = torch.randn(2, 21, 32); p = _parallel(b, x); st = {}
            r = torch.cat([_rec_step(b, x[:, t:t + 1], st) for t in range(21)], 1)
    finally: _SAMP.clear(); _SAMP.update(s0)
    assert torch.allclose(p, r, atol=1e-4), float((p - r).abs().max())
    assert 'sharp2' in st


def test_muon_skip_bias_leaves_bias_like_parameters_to_adam():
    from platypus.protection import muon_prep
    m, c = _model(mix_query=True, pu_k=8, muon=True, muon_skip_bias=1)
    b = m.blocks[1]; m.train()
    for p in m.parameters(): p.grad = torch.randn_like(p) if p.ndim == 2 else None
    muon_prep(m, c)
    assert b.pu_b.grad is not None and b.film_g.grad is not None and b.Wk.weight.grad is None
    c.muon_skip_bias = 0
    for p in m.parameters(): p.grad = torch.randn_like(p) if p.ndim == 2 else None
    muon_prep(m, c); assert b.pu_b.grad is None


def test_padded_readout_prints_both_lines(capsys):
    from platypus.inference import trunk_vc as TV
    m, c = _model(mix_query=True, mix_sharp_blocks=(1,), mix_sharp_window=32, mix_sharp_dim=32, mix_sharp_heads=2, mix_sharp_diff=1)
    c.inf_trunk_ref_behave_n = 8; c.inf_trunk_ref_pad = 1
    TV.ref_behave_report(m, c, 0, 1)
    out = capsys.readouterr().out
    assert 'BEHAVIOURAL MINIMAL PAIRS | visit 1]' in out and 'BEHAVIOURAL MINIMAL PAIRS, PADDED | visit 1]' in out


def test_trunk_binding_reports_the_subtracted_share(capsys):
    from platypus.inference import trunk_vc as TV
    m, c = _model(mix_query=True, mix_sharp_blocks=(1,), mix_sharp_window=32, mix_sharp_dim=32, mix_sharp_heads=2, mix_sharp_diff=1); c.inf_trunk_ref_behave_n = 8
    TV.ref_bind_report(m, c, 0, 1)
    out = [l for l in capsys.readouterr().out.splitlines() if 'TRUNK BINDING' in l][0]
    assert 'subtracted share 0.20' in out and all('_shlam' not in b.__dict__ for b in m.blocks)
