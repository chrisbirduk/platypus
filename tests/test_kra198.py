"""kra198: prefix-aligned write (mix_align) on the separate-query path - the block equals the core fed keys shifted one step, it stays
causal, the plain path ignores it, and it is off by default."""
import platypus  # noqa: F401
import torch
from platypus.config import Config
from platypus.layers import DeltaBlock


def _block(align, q=True, decay=True, seed=0):
    c = Config()
    for k, v in dict(mix_heads=4, mix_conv=0, mix_query=q, mix_beta_tok=True, mix_head_dim=0, mix_beta_max=2.0, dp_steps=1,
                     mix_decay=decay, mix_decay_bias=-8.0, mix_align=align).items():
        setattr(c, k, v)
    torch.manual_seed(seed); b = DeltaBlock(32, 32); b.setup_mixer(c); b.eval(); return b


def test_off_by_default():
    assert Config().mix_align is False


def test_equals_shifted_keys():
    a = _block(False); b = _block(True); b.load_state_dict(a.state_dict(), strict=False)
    h = torch.randn(2, 40, 32)
    with torch.no_grad():
        ob = b.mix(h, h, 2, 40)
        Wk = a.Wk.weight.data.clone()                                        # the unaligned block with its key projection fed h shifted one step = same keys shifted
        hs = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
        a.Wk = torch.nn.Linear(32, 32, bias=False); a.Wk.weight.data.copy_(Wk)
        orig = a.Wk.forward; a.Wk.forward = lambda x: orig(torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1))
        oa = a.mix(h, h, 2, 40)
    assert torch.allclose(oa, ob, atol=1e-5), (oa - ob).abs().max()
    assert not torch.allclose(ob, _block(False).mix(h, h, 2, 40), atol=1e-4)


def test_causal():
    b = _block(True); h = torch.randn(1, 30, 32); h2 = h.clone(); h2[:, 20:] += torch.randn(1, 10, 32)
    with torch.no_grad(): o1 = b.mix(h, h, 1, 30); o2 = b.mix(h2, h2, 1, 30)
    assert torch.allclose(o1[:, :20], o2[:, :20], atol=1e-5)


def test_plain_path_unchanged():
    a = _block(False, q=False); b = _block(True, q=False); b.load_state_dict(a.state_dict(), strict=False)
    assert b.align is False
    h = torch.randn(2, 24, 32)
    with torch.no_grad(): assert torch.allclose(a.mix(h, h, 2, 24), b.mix(h, h, 2, 24), atol=1e-6)
