"""Phase 2 numerical equivalence and pruning verification tests.

Non-torch structural checks always run; torch numerical-equivalence tests
auto-skip when torch is unavailable locally and run in CI (Python 3.11 + CPU torch).
"""
import ast
import copy
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_pruned_modules_absent_and_order_consistent():
    """Retired dead modules are removed and every _order.py entry maps to an existing module file."""
    removed = [
        "platypus/inference/smf.py",
        "platypus/inference/reltype.py",
        "platypus/inference/gaussdrift.py",
        "platypus/inference/supmem.py",
        "platypus/inference/jindex.py",
    ]
    for rel in removed:
        assert not os.path.exists(os.path.join(ROOT, rel)), f"expected {rel} to be removed"

    with open(os.path.join(ROOT, "platypus", "_order.py"), encoding="utf-8") as f:
        order_tree = ast.parse(f.read())
    order_assign = [n for n in order_tree.body if isinstance(n, ast.Assign)]
    order = ast.literal_eval(order_assign[0].value)

    seen_mods = {}
    for mod, sym in order:
        parts = mod.split(".")
        fp = os.path.join(ROOT, "platypus", *parts) + ".py"
        assert os.path.exists(fp), f"_order.py references missing module platypus.{mod}"
        if mod not in seen_mods:
            with open(fp, encoding="utf-8") as f:
                t = ast.parse(f.read())
            names = set()
            for n in t.body:
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                    names.add(n.name)
                else:
                    for x in ast.walk(n):
                        if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                            names.add(x.id)
            seen_mods[mod] = names
        if sym == "_nm":
            continue
        assert sym in seen_mods[mod], f"_order.py symbol {sym!r} missing from platypus.{mod}"


def _tiny_model_and_cfg():
    torch = pytest.importorskip("torch")
    from platypus.config import Config
    from platypus.model import Model

    torch.manual_seed(42)
    cfg = Config(
        d_model=32,
        d_state=32,
        d_ff=64,
        n_layers=2,
        seq_len=64,
        n_domains=2,
        ngram_emb=(),
        pu_k=0,
        pos_emb=False,
        side_w=0,
        inf_kmi=0,
        inf_kmc=0,
    )
    model = Model(cfg)
    model.eval()
    return torch, cfg, model


def test_pos_zero_skip_exact_equivalence():
    torch, cfg, model = _tiny_model_and_cfg()
    assert not model.pos.weight.requires_grad
    assert float(model.pos.weight.abs().max()) == 0.0

    x = torch.randint(32, 120, (2, 24))
    with torch.no_grad():
        y_skip = model(x, 0)
        # Temporarily force the pos_emb branch on (still zero weights -> identical output)
        cfg.pos_emb = True
        model.pos.weight.requires_grad_(True)
        y_add = model(x, 0)
    assert torch.equal(y_skip, y_add)


def test_cf_capture_batch_matches_single_item():
    torch, cfg, model = _tiny_model_and_cfg()
    from platypus.inference.closed_form import _cf_capture_batch, _ws_batch, _ws_run
    from platypus.private import _HCAP

    mo = model.blocks[-1].mlp_out
    cap = {"on": False, "x": None}
    hk = mo.register_forward_hook(lambda m_, i_, o_: cap.__setitem__("x", i_[0].detach()) if cap["on"] else None)
    try:
        specs = [
            (b"So Alpha is connected to Beta.", [24, 25, 26, 27], 0),
            (b"So Gamma is connected to Delta.", [24, 25, 26, 27, 28], 1),
            (b"So Epsilon is connected to Zeta.", [26, 27, 28], 0),
        ]
        batched = _cf_capture_batch(model, cap, specs, want_z=True, chunk=2)
        for idx, (txt, pos, sl) in enumerate(specs):
            X, _ = _ws_batch(model, [txt])
            ps = torch.tensor(pos, dtype=torch.long, device=X.device)
            cap["on"] = True
            _HCAP["on"] = True
            _HCAP["z"] = None
            try:
                _ws_run(model, X, sl)
            finally:
                cap["on"] = False
                _HCAP["on"] = False
            k_ref = cap["x"][0, ps].float()
            z_ref = _HCAP["z"][0, ps].float()
            k_got, z_got = batched[idx]
            assert torch.allclose(k_got, k_ref, atol=1e-5)
            assert torch.allclose(z_got, z_ref, atol=1e-5)
    finally:
        hk.remove()


def test_cf_opt_head_only_matches_full_trunk_hook():
    torch, cfg, model = _tiny_model_and_cfg()
    import torch.nn.functional as F
    from platypus.inference.closed_form import _cf_capture_batch, _cf_opt_head_only, _ws_batch, _ws_run

    mo = model.blocks[-1].mlp_out
    cap = {"on": False, "x": None}
    hk_cap = mo.register_forward_hook(lambda m_, i_, o_: cap.__setitem__("x", i_[0].detach()) if cap["on"] else None)

    specs_raw = [
        (b"So Alpha is connected to ", b"Beta.", 0, [(0, ord("G"))]),
        (b"So Gamma is connected to ", b"Delta.", 0, [(0, ord("B")), (1, ord("x"))]),
        (b"So Zeta is connected to ", b"Omega.", 1, []),
    ]
    cap_specs = []
    meta = []
    for pr, tg, sl, negs in specs_raw:
        X, _ = _ws_batch(model, [pr + tg])
        T1 = X.shape[1] - 1
        ps = list(range(len(pr) - 1, min(T1, len(pr) + len(tg) - 1)))
        cap_specs.append((pr + tg, ps, sl))
        meta.append((pr, tg, sl, X, torch.tensor(ps, dtype=torch.long, device=X.device), negs))
    try:
        captured = _cf_capture_batch(model, cap, cap_specs, want_z=True)
    finally:
        hk_cap.remove()

    # Build items_ for _cf_opt_head_only
    items = []
    for idx, (pr, tg, sl, X, ps, negs) in enumerate(meta):
        _, z0 = captured[idx]
        t_tok = X[0, ps + 1]
        iw = torch.ones(len(ps), dtype=torch.float32, device=X.device)
        items.append((z0, t_tok, sl, iw, negs))

    for ct9w, sc9w in [(0.0, 0.0), (0.5, 0.2)]:
        ds_fast = _cf_opt_head_only(model, items, lr_=0.05, st_=10, ct9w_=ct9w, sc9w_=sc9w)
        # Reference: exact full-trunk forward-hook Adam per item
        ds_ref = []
        for idx, (pr, tg, sl, X, ps, negs) in enumerate(meta):
            t_tok = X[0, ps + 1]
            iw = torch.ones(len(ps), dtype=torch.float32, device=X.device)
            d = torch.zeros(model.embed.weight.shape[1], device=X.device, requires_grad=True)
            opt = torch.optim.Adam([d], lr=0.05)
            for _ in range(10):
                opt.zero_grad()
                cur_d = d
                hk_o = mo.register_forward_hook(
                    lambda m_, i_, o_, ps_=ps, dd_=cur_d: o_ + F.one_hot(ps_, o_.shape[1]).to(o_.dtype).sum(0)[None, :, None] * dd_.to(o_.dtype)
                )
                try:
                    lg = _ws_run(model, X, sl, grad_=True)[0, ps]
                finally:
                    hk_o.remove()
                lo = (F.cross_entropy(lg, t_tok, reduction="none") * iw).mean()
                if ct9w > 0 and negs:
                    lc = 0.0
                    for k_i, b_i in negs:
                        if k_i < lg.shape[0]:
                            lc = lc + F.softplus(lg[k_i, b_i] - lg[k_i, t_tok[k_i]])
                    lo = lo + ct9w * lc / len(negs)
                if sc9w > 0:
                    lo = lo + sc9w * d.pow(2).mean()
                lo.backward()
                opt.step()
            ds_ref.append(d.detach())

        for df, dr in zip(ds_fast, ds_ref):
            assert torch.allclose(df, dr, atol=1e-4, rtol=1e-4), f"max diff={(df - dr).abs().max()}"


def test_distill_wake_loss_streaming_matches_combined():
    torch, cfg, model = _tiny_model_and_cfg()
    import numpy as np
    from platypus.inference.distill import distill_wake_loss

    cfg.inf_distill_wake_rows = 2
    cfg.inf_distill_replay = 2
    cfg.inf_distill_rtx = 2
    cfg.inf_distill_replay_w = 0.7
    cfg.inf_distill_align = 0.5
    cfg.inf_distill_align_detach = 1
    cfg.inf_rule_world_align = 0.4
    cfg.inf_rti_rows = 2
    cfg.inf_rret = 1
    cfg.inf_rret_rows = 2
    cfg.inf_rret_w = 0.1

    rs_init = np.random.RandomState(1234)
    D_template = {
        "rs": rs_init,
        "bysl": {
            0: [
                (b"Who knows Alpha? ", b"Beta.", 0, ("fact", "k1"), None, None),
                (b"Who knows Gamma? ", b"Delta.", 0, ("fact", "k2"), None, None),
            ]
        },
        "decl": {
            ("fact", "k1"): (b"Alpha is friends with Beta.", 21),
            ("fact", "k2"): (b"Gamma is friends with Delta.", 21),
        },
        "rpl": {0: [b"Alpha is friends with Beta.", b"Gamma is friends with Delta."]},
        "rtx": {0: [b"The quick brown fox jumps.", b"Pack my box with five jugs."]},
        "rtxv": {0: [(b"Who knows Alpha? ", b"Alpha is friends with Beta.", 21), (b"Who knows Gamma? ", b"Gamma is friends with Delta.", 21)]},
        "rwal": {0: [(b"Alpha -> Gamma", b"Alpha -> Beta -> Gamma"), (b"Beta -> Delta", b"Beta -> Gamma -> Delta")]},
        "lf": {0: [(b"Ask about Alpha? ", ("fact", "k1")), (b"Ask about Gamma? ", ("fact", "k2"))]},
        "para": {0: [(b"Tell about Alpha? ", ("fact", "k1")), (b"Tell about Gamma? ", ("fact", "k2"))]},
        "rtir": [
            (b"So Alpha is linked to ", b"Gamma.", 0, ("rti", "r1")),
            (b"So Beta is linked to ", b"Delta.", 0, ("rti", "r2")),
        ],
        "rret": [
            (b"So Alpha is linked to ", b"Wrong.", 0, ("rret", "x1")),
            (b"So Beta is linked to ", b"Nope.", 0, ("rret", "x2")),
        ],
        "n": 0,
        "losses": [],
        "rl": [],
        "rtxl": [],
        "al": [],
        "rtil": [],
        "rretl": [],
        "rtxa": [],
    }

    w = 0.25
    # 1. Combined backward (bwd_w=None)
    model.zero_grad(set_to_none=True)
    D1 = copy.deepcopy(D_template)
    model.__dict__["_dtw"] = D1
    loss = distill_wake_loss(model, cfg, bwd_w=None)
    assert torch.is_tensor(loss) and torch.isfinite(loss)
    (w * loss).backward()
    grads_combined = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    # 2. Streaming backward (bwd_w=w)
    model.zero_grad(set_to_none=True)
    D2 = copy.deepcopy(D_template)
    model.__dict__["_dtw"] = D2
    ran = distill_wake_loss(model, cfg, bwd_w=w)
    assert ran is True
    grads_stream = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    assert set(grads_combined.keys()) == set(grads_stream.keys())
    assert len(grads_stream) > 0
    for n in grads_combined:
        assert torch.allclose(grads_stream[n], grads_combined[n], atol=1e-5, rtol=1e-4), (
            f"grad mismatch on {n}: max diff={(grads_stream[n] - grads_combined[n]).abs().max()}"
        )
    for k in ("losses", "rl", "rtxl", "al", "rtil", "rretl", "rtxa", "rwa", "al_lf", "al_pa"):
        assert len(D1.get(k, [])) == len(D2.get(k, [])) > 0, f"stat list {k} mismatch"
        for a, b in zip(D1[k], D2[k]):
            assert abs(a - b) < 1e-5, f"stat {k} mismatch: {a} vs {b}"


def test_inf_score_batch_matches_single_item_scorers():
    torch, cfg, model = _tiny_model_and_cfg()
    import numpy as np
    from platypus.inference.evaluate import _inf_lps
    from platypus.inference.readouts import _inf_score1, _inf_score_batch
    from platypus.inference.selftaught import _inf_lp

    specs = [
        ("So Alpha is connected to ", ["Beta", "Gamma", "Delta"], 0),
        ("So Epsilon is connected to ", ["Zeta", "Eta", "Theta", "Iota"], 1),
        ("So Kappa is connected to ", ["Lambda", "Mu"], 0),
    ]

    # 1. Matches _inf_lp (raw summed log-prob, max_len=cfg.seq_len)
    batch_lp = _inf_score_batch(model, cfg, specs, False, dec_=None, max_len_=int(cfg.seq_len), chunk_=4)
    for (pr, cs, sl), got in zip(specs, batch_lp):
        ref = np.array(_inf_lp(model, cfg, pr, cs, sl, False), dtype=np.float64)
        assert np.allclose(got, ref, atol=1e-5), f"lp mismatch: {got} vs {ref}"

    # 2. Matches _inf_lps (dec_=True) and _inf_score1
    batch_dec = _inf_score_batch(model, cfg, specs, False, dec_=True, chunk_=4)
    for (pr, cs, sl), got in zip(specs, batch_dec):
        ref = _inf_lps(model, cfg, pr, cs, sl, False, dec_=True)
        assert np.allclose(got, ref, atol=1e-5), f"lps mismatch: {got} vs {ref}"
        assert int(np.argmax(got)) == _inf_score1(model, cfg, pr, cs, sl, False, dec_=True)
