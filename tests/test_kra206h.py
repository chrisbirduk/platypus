"""kra206h: hierarchical focus (focus_slow) - a slow self-supervised level added to every separate query"""
import platypus  # noqa: F401
import torch
from platypus.config import Config


def _cfg(on=1):
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 128; c.mix_query = True; c.mix_heads = 2; c.mix_conv = 4
    c.ngram_emb = (2, 3); c.ngram_size = 1024; c.focus_slow = on; c.inf_trunk_ref_behave_n = 6; return c


def _model(on=1):
    from platypus.model import Model
    torch.manual_seed(0); return Model(_cfg(on))


def test_off_by_default():
    assert Config().focus_slow == 0
    m = _model(0); assert m.slow_focus is None and all(getattr(b, 'fq', None) is None for b in m.blocks)


def test_on_starts_as_a_no_op_and_is_wired():
    m = _model(1); m.eval(); x = torch.randint(0, 256, (2, 40))
    assert m.slow_focus is not None and all(getattr(b, 'fq', None) is not None and float(b.fq.weight.abs().sum()) == 0 for b in m.blocks)
    with torch.no_grad():
        a = m(x, 0); sf = m._modules.pop('slow_focus'); m.slow_focus = None; b = m(x, 0); m.slow_focus = sf
    assert torch.allclose(a, b, atol=1e-5)                                  # P_l = 0: the trunk computes what it computed without the level
    with torch.no_grad():
        for bl in m.blocks: bl.fq.weight.normal_(0, 0.5)
        c = m(x, 0)
    assert not torch.allclose(a, c, atol=1e-4)                              # the slow state reaches the queries
    from platypus.slowfocus import _FOCUS
    assert _FOCUS['z'] is None                                               # cleared after the forward


def test_jepa_loss_and_query_gradients_reach_the_slow_level():
    from platypus.slowfocus import _FOCUS
    m = _model(1); m.train(); x = torch.randint(0, 256, (2, 60))
    for bl in m.blocks: torch.nn.init.normal_(bl.fq.weight, 0, 0.02)
    _FOCUS['want'] = True; out = m(x, 0)
    fs = m.__dict__.pop('_fs_last'); assert _FOCUS['want'] is False and fs.shape[:2] == (2, 60)
    l = out.float().pow(2).mean() + m.slow_focus.jepa(fs); l.backward()
    assert m.slow_focus.hw.weight.grad is not None and float(m.slow_focus.hw.weight.grad.abs().sum()) > 0
    assert m.slow_focus.hp[0].weight.grad is not None and all(bl.fq.weight.grad is not None for bl in m.blocks)
    m(x, 0); assert '_fs_last' not in m.__dict__                            # only the step's main forward keeps its states
    assert 'slow gate fires' in m.slow_focus.report(1, m.blocks)


def test_binding_readout_runs_with_focus(capsys):
    from platypus.inference.trunk_vc import ref_bind_report
    m = _model(1); ref_bind_report(m, m.cfg, 0, 1); assert '[TRUNK BINDING | visit 1]' in capsys.readouterr().out


def test_training_loop_sets_and_uses_the_main_forward_flag():
    import inspect, platypus.train as T
    src = inspect.getsource(T.train_domain)
    assert src.count("_FOC['want']=True") == 3 and src.count("model.slow_focus.jepa(") == 2 and "slow focus JEPA" in src
