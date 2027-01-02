"""kra209c: dream-sampler separate-query fix, Muon-safe sharp read (flat biases, Adam-stepped output), readout caches kept off the
teachers, the copy-batch switch, and two readouts (surprise boundaries, radial familiarity)."""
import platypus  # noqa: F401
import pytest
import torch
import torch.nn.functional as F
from platypus.config import Config


def test_new_switches_off_by_default():
    c = Config()
    assert not c.mix_sharp_adam_out and not c.mix_sharp_nocopy and not c.samp_query
    assert int(c.inf_surp_bound_readout) == 0 and int(c.inf_radial_readout) == 0


def _qblock(mk=0, sharp=False, seed=0, W=8):
    from platypus.layers import DeltaBlock
    c = Config()
    for k, v in dict(mix_heads=4, mix_conv=mk, mix_query=True, mix_beta_tok=True, mix_head_dim=0, mix_beta_max=2.0, dp_steps=1,
                     mix_decay=True, mix_decay_bias=-8.0, mix_sharp_window=W, mix_sharp_dim=16, mix_sharp_heads=2).items():
        setattr(c, k, v)
    torch.manual_seed(seed); b = DeltaBlock(32, 32); b.setup_mixer(c)
    if sharp: b.setup_sharp(c)
    b.eval()
    with torch.no_grad():
        b.Wq.weight.add_(torch.randn_like(b.Wq.weight) * 0.5)                    # the query really differs from the key
        if mk: b.conv_q.add_(torch.randn_like(b.conv_q) * 0.3); b.conv_k.add_(torch.randn_like(b.conv_k) * 0.3)
        if sharp: b.sh_o.weight.normal_(0, 0.3); b.sh_rel.add_(torch.randn_like(b.sh_rel) * 0.2)
    return b


def _parallel(b, x):
    B, T, _ = x.shape; hl = b.ln(x); out = b.mix(hl, x, B, T)
    g = b.gate(hl if getattr(b, 'gate_ln', False) else x); x1 = x + b.Wout(out * F.silu(g))
    return x1 + b.mlp_out(F.gelu(b.mlp_in(b.norm(x1))))


@pytest.mark.parametrize('mk', [0, 4])
@pytest.mark.parametrize('sharp', [False, True])
@pytest.mark.parametrize('W', [0, 32])
def test_sampler_reads_with_the_query_like_training(mk, sharp, W):
    from platypus.sampler import _rec_step, _SAMP
    b = _qblock(mk=mk, sharp=sharp, seed=1)
    s0 = dict(_SAMP); _SAMP['q'] = True; _SAMP['W'] = W; _SAMP['bf16'] = False; _SAMP['mm'] = False
    try:
        with torch.no_grad():
            T = 21; x = torch.randn(2, T, 32); p = _parallel(b, x); st = {}
            r = torch.cat([_rec_step(b, x[:, t:t + 1], st) for t in range(T)], 1)
    finally: _SAMP.clear(); _SAMP.update(s0)
    assert torch.allclose(p, r, atol=1e-4), (mk, sharp, W, float((p - r).abs().max()))


def test_old_sampler_differs_with_a_separate_query():
    """the control (samp_query off) keeps the old read, which does NOT match training once the query differs from the key"""
    from platypus.sampler import _rec_step, _SAMP
    b = _qblock(mk=0, seed=2)
    s0 = dict(_SAMP); _SAMP['q'] = False; _SAMP['W'] = 0
    try:
        with torch.no_grad():
            x = torch.randn(2, 15, 32); p = _parallel(b, x); st = {}
            r = torch.cat([_rec_step(b, x[:, t:t + 1], st) for t in range(15)], 1)
    finally: _SAMP.clear(); _SAMP.update(s0)
    assert not torch.allclose(p, r, atol=1e-3)


def _model(**kw):
    from platypus.model import Model
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.muon = True
    for k, v in kw.items(): setattr(c, k, v)
    torch.manual_seed(3); return Model(c), c


def test_biases_are_flat_and_the_output_stays_on_adam():
    from platypus.protection import muon_prep
    m, c = _model(mix_query=True, mix_sharp_blocks=(1,), mix_sharp_window=16, mix_sharp_dim=32, mix_sharp_heads=2, mix_sharp_adam_out=True)
    b = m.blocks[1]; assert b.sh_rel.ndim == 1 and b.sh_scale.ndim == 1
    m.train(); m.features(torch.randint(0, 256, (2, 30))).pow(2).mean().backward()
    with torch.no_grad(): b.sh_o.weight.grad = torch.randn_like(b.sh_o.weight)   # a gradient to route (zero output: the first backward gives none upstream)
    muon_prep(m, c)
    assert b.sh_o.weight.grad is not None and b.sh_rel.grad is not None           # left for Adam
    assert b.Wk.weight.grad is None                                                # stepped by Muon (gradient cleared)


def test_without_the_switch_the_output_goes_to_muon():
    from platypus.protection import muon_prep
    m, c = _model(mix_query=True, mix_sharp_blocks=(1,), mix_sharp_window=16, mix_sharp_dim=32, mix_sharp_heads=2)
    b = m.blocks[1]; m.train(); m.features(torch.randint(0, 256, (2, 30))).pow(2).mean().backward()
    with torch.no_grad(): b.sh_o.weight.grad = torch.randn_like(b.sh_o.weight)
    muon_prep(m, c); assert b.sh_o.weight.grad is None


def test_attention_block_bias_flat_and_unchanged_output():
    """the C2 attention block's relative bias is flat now; a flat and a (heads, W) bias give the same read"""
    from platypus.layers import _local_attn
    torch.manual_seed(4); B, T, H, D, W = 2, 20, 2, 16, 8
    k = torch.randn(B, T, D); v = torch.randn(B, T, D); q = torch.randn(B, T, D); sc = torch.full((H,), 2.0); rel = torch.randn(H, W)
    assert torch.allclose(_local_attn(k, v, H, B, T, sc, rel, W, q=q), _local_attn(k, v, H, B, T, sc, rel.reshape(-1), W, q=q), atol=1e-6)


def test_readout_caches_cleared_and_never_copied_to_teachers(capsys):
    from platypus.inference import trunk_vc as TV
    from platypus.sampler import _frozen_blocks
    m, c = _model(mix_query=True, mix_sharp_blocks=(1,), mix_sharp_window=32, mix_sharp_dim=32, mix_sharp_heads=2); c.inf_trunk_ref_behave_n = 12
    TV.ref_bind_report(m, c, 0, 1)
    assert all('_shkq' not in b.__dict__ and '_shshare' not in b.__dict__ for b in m.blocks)
    m.blocks[1]._shkq = (torch.zeros(2, 4, 8), torch.zeros(2, 4, 8)); m.blocks[1]._shshare = 0.5
    cp = _frozen_blocks(m, [])
    assert '_shkq' not in cp[1].__dict__ and '_shshare' not in cp[1].__dict__ and '_shkq' in m.blocks[1].__dict__


def test_nocopy_switch_keeps_the_sharp_read_out_of_copy_batches():
    from platypus.inference.distill import _sharp_off, _copy_params
    from platypus.layers import _SHARP_OFF
    m, c = _model(mix_query=True, mix_sharp_blocks=(1,), mix_sharp_window=16, mix_sharp_dim=32, mix_sharp_heads=2)
    with torch.no_grad(): m.blocks[1].sh_o.weight.normal_(0, 0.2)
    x = torch.randint(0, 256, (2, 30)); m.train()
    c.mix_sharp_nocopy = True
    names = {id(p): n for n, p in m.named_parameters()}
    assert not any('.sh_' in names[id(p)] for p in _copy_params(m, c))
    with _sharp_off(c):
        assert _SHARP_OFF['on']
        m.features(x).pow(2).mean().backward()
    assert not _SHARP_OFF['on']
    assert all(p.grad is None for n, p in m.named_parameters() if '.sh_' in n)      # the sharp read took no part
    assert m.blocks[1].Wk.weight.grad is not None
    c.mix_sharp_nocopy = False
    with _sharp_off(c): assert not _SHARP_OFF['on']
    assert any('.sh_' in names[id(p)] for p in _copy_params(m, c))


def test_auc():
    from platypus.inference.trunk_vc import _auc
    assert _auc([3, 4, 5], [0, 1, 2]) == 1.0 and _auc([0, 1], [2, 3]) == 0.0 and abs(_auc([1, 1], [1, 1]) - 0.5) < 1e-9


def test_surprise_boundary_readout_runs_and_restores_state(monkeypatch):
    from platypus.inference import trunk_vc as TV, epimem
    from platypus.layers import _SURP_CAP
    m, c = _model(mix_query=True, mix_sharp_blocks=(1,), mix_sharp_window=32, mix_sharp_dim=32, mix_sharp_heads=2)
    monkeypatch.setattr(epimem, '_wspans', lambda b, Le, mode, win, maxl=16: [(4, 8)] if Le > 12 else [])
    txts = [b'Alpo met Bexo at the old mill.', b'Zorba gave Quill a lamp.', b'Nothing.'] * 5
    rng0 = torch.get_rng_state(); was = m.training
    line = TV.surprise_boundary_report(m, c, txts, 0, n=12)
    assert torch.equal(rng0, torch.get_rng_state()) and m.training == was
    assert 'SURPRISE BOUNDARIES' in line and 'block 1: inside-name AUC' in line and 'block 2:' in line
    assert not _SURP_CAP['on'] and _SURP_CAP['out'] == []
