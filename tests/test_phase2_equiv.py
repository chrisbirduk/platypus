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


def test_pruned_modules_absent_and_modules_consistent():
    """Retired dead modules and single-file export scaffolding are removed and MODULES files all exist."""
    removed = [
        "platypus/inference/smf.py",
        "platypus/inference/reltype.py",
        "platypus/inference/gaussdrift.py",
        "platypus/inference/supmem.py",
        "platypus/inference/jindex.py",
        "platypus/_order.py",
        "scripts/export_single_file.py",
    ]
    for rel in removed:
        assert not os.path.exists(os.path.join(ROOT, rel)), f"expected {rel} to be removed"

    with open(os.path.join(ROOT, "platypus", "__init__.py"), encoding="utf-8") as f:
        init_tree = ast.parse(f.read())
    mods = None
    for n in init_tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "MODULES" for t in n.targets):
            mods = ast.literal_eval(n.value)
            break
    assert mods, "MODULES tuple missing from platypus/__init__.py"
    for mod in mods:
        fp = os.path.join(ROOT, "platypus", *mod.split(".")) + ".py"
        assert os.path.exists(fp), f"MODULES entry platypus.{mod} missing file {fp}"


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
        ngram_emb=(2, 3),
        ngram_size=1024,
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
    cap = {"on": False, "k": []}
    hk = mo.register_forward_hook(lambda m_, i_, o_: cap["k"].append(i_[0].detach().float()) if cap["on"] else None)
    try:
        specs = [
            (0, b"So Alpha is connected to Beta.", 24, 29),
            (1, b"So Gamma is connected to Delta.", 24, 30),
            (0, b"So Epsilon is connected to Zeta.", 26, 31),
        ]
        K_batched, Z_batched = _cf_capture_batch(model, cap, specs, want_z=True, chunk=2)
        for idx, (sl, txt, p0, p1) in enumerate(specs):
            X, _ = _ws_batch(model, [txt])
            cap["on"] = True
            cap["k"] = []
            _HCAP["on"] = True
            _HCAP["h"] = None
            try:
                _ws_run(model, X, sl)
            finally:
                cap["on"] = False
                _HCAP["on"] = False
            k_ref = cap["k"][-1][0, p0:p1].float()
            z_ref = _HCAP["h"][0, p0:p1].float()
            assert torch.allclose(K_batched[idx], k_ref, atol=1e-5)
            assert torch.allclose(Z_batched[idx], z_ref, atol=1e-5)
    finally:
        hk.remove()


def test_cf_opt_head_only_matches_full_trunk_hook():
    torch, cfg, model = _tiny_model_and_cfg()
    import torch.nn.functional as F
    from platypus.inference.closed_form import _cf_capture_batch, _cf_opt_head_only, _ws_batch, _ws_run

    mo = model.blocks[-1].mlp_out
    cap = {"on": False, "k": []}
    hk_cap = mo.register_forward_hook(lambda m_, i_, o_: cap["k"].append(i_[0].detach().float()) if cap["on"] else None)

    specs_raw = [
        (b"So Alpha is connected to ", b"Beta.", 0, [(0, ord("B"), ord("G"))]),
        (b"So Gamma is connected to ", b"Delta.", 0, [(0, ord("D"), ord("B")), (1, ord("e"), ord("x"))]),
        (b"So Zeta is connected to ", b"Omega.", 1, []),
    ]
    cap_specs = []
    meta = []
    for pr, tg, sl, dv9 in specs_raw:
        txt = pr + tg
        X, _ = _ws_batch(model, [txt])
        p0 = len(pr) - 1
        p1 = min(X.shape[1] - 1, len(txt) - 1)
        cap_specs.append((sl, txt, p0, p1))
        meta.append((sl, X, p0, p1, dv9))
    try:
        _, Z_cap = _cf_capture_batch(model, cap, cap_specs, want_z=True)
    finally:
        hk_cap.remove()

    items = []
    for idx, (sl, X, p0, p1, dv9) in enumerate(meta):
        yt = X[0, p0 + 1:p1 + 1]
        items.append({"sl": sl, "z0": Z_cap[idx], "yt": yt, "dv9": dv9})

    for ct9w, sc9w in [(0.0, 0.0), (0.5, 0.2)]:
        ds_fast, _, _ = _cf_opt_head_only(model, items, lr_=0.5, st_=10, ct9w_=ct9w, sc9w_=sc9w)
        # Reference: exact full-trunk forward-hook Adam per item
        ds_ref = []
        for idx, (sl, X, p0, p1, dv9) in enumerate(meta):
            yt = X[0, p0 + 1:p1 + 1]
            dl = torch.zeros(p1 - p0, model.embed.weight.shape[1], device=X.device, requires_grad=True)
            opt = torch.optim.Adam([dl], lr=0.5 * 0.1)
            sv = None
            for s9 in range(10):
                opt.zero_grad()
                cur_dl = dl

                def _hook(m_, i_, o_, a_=p0, b_=p1, d_=cur_dl):
                    o2 = o_.clone()
                    o2[0, a_:b_] = o2[0, a_:b_] + d_.to(o_.dtype)
                    return o2

                hk_o = mo.register_forward_hook(_hook)
                try:
                    lg = _ws_run(model, X, sl, grad_=True)[0, p0:p1]
                finally:
                    hk_o.remove()
                lo = F.cross_entropy(lg, yt) + 1e-3 * (dl ** 2).sum()
                if ct9w > 0 and dv9:
                    jj = torch.tensor([d[0] for d in dv9], device=X.device)
                    mg = lg[jj, [d[1] for d in dv9]] - lg[jj, [d[2] for d in dv9]]
                    lo = lo + ct9w * F.softplus(-mg).mean()
                if sc9w > 0:
                    if s9 == 0:
                        sv = lg.detach().scatter(1, yt[:, None], -1e9).argmax(1)
                    ms = lg.gather(1, yt[:, None])[:, 0] - lg.gather(1, sv[:, None])[:, 0]
                    lo = lo + sc9w * F.softplus(-ms).mean()
                lo.backward()
                opt.step()
            ds_ref.append(dl.detach().float())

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
        "rtxv": {0: [(b"Who knows Alpha? ", b"Alpha is friends with Beta.", 21), (b"Who really knows Gamma? ", b"Gamma is friends with Delta.", 21)]},
        "rwal": {0: [(b"Alpha -> Gamma", b"Alpha -> Beta -> Gamma"), (b"Beta -> Delta now", b"Beta -> Gamma -> Delta now")]},
        "lf": {0: [(b"Ask about Alpha? ", ("fact", "k1")), (b"Ask more about Gamma? ", ("fact", "k2"))]},
        "para": {0: [(b"Tell about Alpha? ", ("fact", "k1")), (b"Tell more about Gamma? ", ("fact", "k2"))]},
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


def test_mersenne_ngram_idx_bit_exact():
    torch = pytest.importorskip("torch")
    from platypus.ngrams import _NG_A, _NG_C, _NG_P, _cols, _ngram_idx

    torch.manual_seed(7)
    x = torch.randint(0, 256, (4, 64), dtype=torch.long)
    cols = _cols(x, 4)

    def ref_idx(cols_, n, size, salt=0):
        base = 1000003 + 7777 * salt
        h = torch.full_like(cols_[0], n)
        for i in range(n):
            h = (h * base + cols_[i] + 1) % _NG_P
        return ((h * _NG_A[salt % 4] + _NG_C[salt % 4] + salt // 4) % _NG_P) % size

    for n in (2, 3, 4):
        for salt in (0, 1, 2, 3):
            for size in (4096, 8192, 65536, 131072, 10000):
                got = _ngram_idx(cols, n, size, salt)
                ref = ref_idx(cols, n, size, salt)
                assert torch.equal(got, ref), f"mismatch for n={n}, salt={salt}, size={size}"


def test_spd_solve_matches_lu_solve_ex():
    torch = pytest.importorskip("torch")
    from platypus.protection import _spd_solve

    torch.manual_seed(11)
    M = torch.randn(3, 32, 32)
    A = M @ M.transpose(-1, -2) + 0.1 * torch.eye(32)
    B = torch.randn(3, 32, 16)
    got_b = _spd_solve(A, B)
    ref_b = torch.linalg.solve_ex(A, B)[0]
    assert torch.allclose(A @ got_b, B, atol=1e-4, rtol=1e-4)
    assert torch.allclose(got_b, ref_b, atol=5e-4, rtol=5e-4)

    got_1 = _spd_solve(A[0], B[0])
    ref_1 = torch.linalg.solve_ex(A[0], B[0])[0]
    assert torch.allclose(A[0] @ got_1, B[0], atol=1e-4, rtol=1e-4)
    assert torch.allclose(got_1, ref_1, atol=5e-4, rtol=5e-4)


def test_kf_apply_batch_and_muon_match_sequential():
    torch, cfg, model = _tiny_model_and_cfg()
    from platypus.protection import _kf_apply, _kf_apply_batch, head_center_, muon_apply, muon_prep

    torch.manual_seed(13)
    Us = [torch.randn(16, 24) for _ in range(4)]
    Ps_2d = [(torch.randn(16, 16), torch.randn(24, 24)) for _ in range(4)]
    got_2d = _kf_apply_batch(Ps_2d, Us)
    ref_2d = [_kf_apply(P, u) for P, u in zip(Ps_2d, Us)]
    for g, r in zip(got_2d, ref_2d):
        assert torch.allclose(g, r, atol=1e-5)

    Ps_1d = [(torch.rand(16), torch.rand(24)) for _ in range(4)]
    got_1d = _kf_apply_batch(Ps_1d, Us)
    ref_1d = [_kf_apply(P, u) for P, u in zip(Ps_1d, Us)]
    for g, r in zip(got_1d, ref_1d):
        assert torch.allclose(g, r, atol=1e-5)

    # Smoke-check foreach muon_prep + muon_apply + head_center_
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.randn_like(p) * 0.01
    out = muon_prep(model, cfg)
    assert len(out) > 0
    muon_apply(out, 1e-3)
    head_center_(model)
    for hd in model.heads:
        assert float(hd.weight.mean(0).abs().max()) < 1e-5
        if hd.bias is not None:
            assert abs(float(hd.bias.mean())) < 1e-5


def test_ngram_lazy_step_exact_equivalence():
    torch, cfg, model = _tiny_model_and_cfg()
    from platypus.ngrams import ngram_lazy_step

    cfg.ngram_sparse = True
    cfg.ngram_opt = "adam"
    cfg.ngram_protect = 0.0
    cfg.ngram_lr_mult = 1.0
    cfg.ngram_in_mult = 1.0
    E0 = model.ngram[0]
    W_init = E0.weight.detach().clone()
    rows = torch.tensor([3, 7, 15, 7, 42], dtype=torch.long)
    g_full = torch.zeros_like(W_init)
    torch.manual_seed(19)
    g_full[torch.unique(rows)] = torch.randn(4, W_init.shape[1])
    E0.weight.grad = g_full.clone()
    model.__dict__["_ng_touch"] = {0: [rows]}

    lr = 0.01
    ngram_lazy_step(model, cfg, lr)

    # Manual exact reference Adam step on the touched rows
    u = torch.unique(rows)
    g = g_full[u]
    m = 0.1 * g
    v = 0.001 * g * g
    up = (m / 0.1) / ((v / 0.001).sqrt() + 1e-8)
    W_ref = W_init.clone()
    W_ref[u] -= lr * up
    assert torch.allclose(E0.weight.detach(), W_ref, atol=1e-6)

