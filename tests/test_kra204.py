"""kra204: low-rank private n-gram tables (ngp_rank)."""
import platypus  # noqa: F401
import torch
from platypus.config import Config


def _model(rank):
    from platypus.model import Model
    from platypus.private import ngp_init
    c = Config(); c.d_model = 64; c.n_layers = 2; c.seq_len = 64; c.ngram_emb = (2, 3); c.ngram_size = 1024; c.ngp = (2, 3); c.ngp_rows = 512; c.ngp_rank = rank
    torch.manual_seed(0); m = Model(c); ngp_init(m, c); return m, c


def test_default_full_width():
    assert Config().ngp_rank == 0
    m, c = _model(0)
    assert m.__dict__['_ngp_P'] is None and m.__dict__['_ngp_popt'] is None and m.__dict__['_ngp'][0][0].embedding_dim == 64


def test_low_rank_tables_project_to_model_width_and_learn():
    from platypus.private import ngp_vec
    from platypus.slots import _ngp_step_0
    m, c = _model(4)
    E = m.__dict__['_ngp'][1][0]; P = m.__dict__['_ngp_P'][1]
    assert E.embedding_dim == 4 and tuple(P.weight.shape) == (64, 4)
    x = torch.randint(0, 256, (2, 20)); v = ngp_vec(m, x, 1)
    assert tuple(v.shape) == (2, 20, 64) and float(v.abs().max()) == 0.0            # rows start at zero: a no-op
    (ngp_vec(m, x, 1) * torch.randn(2, 20, 64)).sum().backward()
    assert E.weight.grad is not None
    _ngp_step_0(m, c, 1e-3)
    assert float(E.weight.abs().sum()) > 0                                          # the table learned
    (ngp_vec(m, x, 1) * torch.randn(2, 20, 64)).sum().backward(); _ngp_step_0(m, c, 1e-3)
    w0 = P.weight.detach().clone(); (ngp_vec(m, x, 1) * torch.randn(2, 20, 64)).sum().backward(); _ngp_step_0(m, c, 1e-3)
    assert not torch.allclose(w0, P.weight)                                        # the projection learned
    params = sum(p.numel() for d in m.__dict__['_ngp'] for E_ in m.__dict__['_ngp'][d] for p in [E_.weight]) + sum(m.__dict__['_ngp_P'][d].weight.numel() for d in m.__dict__['_ngp_P'])
    full = sum(E_.weight.numel() for d in _model(0)[0].__dict__['_ngp'] for E_ in _model(0)[0].__dict__['_ngp'][d])
    assert params * 10 < full
