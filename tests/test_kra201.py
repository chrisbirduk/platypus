"""kra201: dual write (mix_dual) - a learned per-head mix of the same-step and prefix-aligned keys on the separate-query path."""
import platypus  # noqa: F401
import torch
from platypus.config import Config
from platypus.layers import DeltaBlock


def _block(align=False, dual=False, bias=0.0, seed=0):
    c = Config()
    for k, v in dict(mix_heads=4, mix_conv=0, mix_query=True, mix_beta_tok=True, mix_head_dim=0, mix_beta_max=2.0, dp_steps=1,
                     mix_decay=True, mix_decay_bias=-8.0, mix_align=align, mix_dual=dual, mix_dual_bias=bias).items():
        setattr(c, k, v)
    torch.manual_seed(seed); b = DeltaBlock(32, 32); b.setup_mixer(c); b.eval(); return b


def test_off_by_default():
    assert Config().mix_dual is False


def test_limits_match_same_step_and_aligned():
    torch.manual_seed(1); h = torch.randn(2, 40, 32)
    same = _block(); al = _block(align=True); al.load_state_dict(same.state_dict(), strict=False)
    d_same = _block(dual=True, bias=40.0); d_same.load_state_dict(same.state_dict(), strict=False)   # gate ~1: same-step keys
    d_al = _block(dual=True, bias=-40.0); d_al.load_state_dict(same.state_dict(), strict=False)      # gate ~0: aligned keys
    with torch.no_grad():
        assert torch.allclose(d_same.mix(h, h, 2, 40), same.mix(h, h, 2, 40), atol=1e-4)
        assert torch.allclose(d_al.mix(h, h, 2, 40), al.mix(h, h, 2, 40), atol=1e-4)
        mid = _block(dual=True); mid.load_state_dict(same.state_dict(), strict=False)
        o = mid.mix(h, h, 2, 40)
        assert not torch.allclose(o, same.mix(h, h, 2, 40), atol=1e-4) and not torch.allclose(o, al.mix(h, h, 2, 40), atol=1e-4)


def test_causal_and_gate_learns():
    b = _block(dual=True); b.train(); h = torch.randn(1, 30, 32); h2 = h.clone(); h2[:, 20:] += torch.randn(1, 10, 32)
    with torch.no_grad(): o1 = b.mix(h, h, 1, 30); o2 = b.mix(h2, h2, 1, 30)
    assert torch.allclose(o1[:, :20], o2[:, :20], atol=1e-5)
    b.mix(h, h, 1, 30).pow(2).sum().backward()
    assert b.Wg.weight.grad is not None and float(b.Wg.weight.grad.abs().sum()) > 0
