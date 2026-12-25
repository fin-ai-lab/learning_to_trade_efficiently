"""The gradient-SNR probes' checks on real data, and the common initialisation the "start of training" probes read.

    python scripts/v2/gradient_snr_selftest.py init FOLD SEED
        The supervised transformer's initialisation, built by train_sharpe_transformer.main ITSELF with the reported
        run's arguments (the shifted sets beyond set 1 left out, which only the steps read): main() is stopped where
        it makes its optimiser -- after the model, the side inputs' scales and the score's scale are set, before any
        step -- and its locals are saved to DATA/v2/gradient_snr/init/<FOLD>_s<SEED>.pt. The predictor in it is also
        the world model's initialisation (train_wm_latent.py: the same torch.manual_seed, the same constructor
        arguments, no other draw from torch's generator before it; checked: pred_kw). As a check, the step-0 panel
        on the test span that the trainer printed (result.json traj[0]: effective share, cost per unit size and the
        Sharpe ratio) is computed again with the trainer's own grading function -- the test year read for this check
        alone, nothing chosen on it.
    python scripts/v2/gradient_snr_selftest.py test FOLD
        The probe's exact Sharpe gradient against train_sharpe_transformer.main --check-grad's own one-pass gradient
        (its model and days: 2 days, float32, the backbone in eval mode); the probe's chunked passes (several chunks
        of stock-days, one day a head chunk) against one pass; in training mode, against one pass with every
        stock-day in one chunk. Repeated draws leave weights, buffers and the cached data as they were; no parameter
        group cut off. The same draw twice: the same gradient. The policy head's inputs rebuilt from the predictor
        equal the dump, the dump's cell means equal the saved head's; the days drawn are training days. Writes
        DATA/v2/gradient_snr/selftest_<FOLD>.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gradient_snr_probe as GP  # noqa: E402
import train_sharpe_decoder as SD  # noqa: E402
import train_sharpe_transformer as ST  # noqa: E402


class Stop(Exception):
    pass


def job_args(fold: int, seed: int) -> list[str]:
    """The reported Supervised (Sharpe) run's arguments in a fold, without the sets beyond set 1."""
    if True:
        a = ["--enc", f"lejepa15_warp_{GP.tag_of(fold)}_p16l8w144_s250k__shift1", "--train", f"{fold - 5}-01-01",
             f"{fold - 1}-12-31", "--test", f"{fold}-01-01", f"{fold}-12-31", "--days", "16", "--grad-rows", "0",
             "--head-as-decoder", "--bucket", "1", "--steps", "2960", "--ramp", "0.1", "--lr", "2.5e-4"] + (
            ["--seed", str(seed)] if seed else [])
    out, skip = [], False
    for x in a:                                                # the sets beyond set 1: read by the steps alone
        if x in ("--copies", "--pool"):
            skip = True
            continue
        if x.startswith("--"):
            skip = False
        if not skip:
            out.append(x)
    return out


def run_main_until_optimiser(argv):
    """train_sharpe_transformer.main with ``argv``, stopped as it makes its optimiser; its locals then."""
    orig = torch.optim.AdamW

    class Cap(orig):
        def __init__(self, *a, **k):
            raise Stop()

    torch.optim.AdamW = Cap
    sys.argv = ["train_sharpe_transformer.py", *argv]
    try:
        ST.main()
    except Stop as e:
        tb = e.__traceback__
        while tb is not None:
            if tb.tb_frame.f_code.co_name == "main" and "model" in tb.tb_frame.f_locals:
                return dict(tb.tb_frame.f_locals)
            tb = tb.tb_next
    finally:
        torch.optim.AdamW = orig
    raise RuntimeError("main() did not reach its optimiser")


def step0_panel(loc) -> dict:
    """train_sharpe_transformer.main's evaluate(B, efq) at step 0, from its own locals (its decisions, outputs and
    model; SD.grade)."""
    model, B, efq = loc["model"], loc["B"], loc["args"].efq
    with torch.no_grad():
        model.eval()
        days = torch.arange(B.nd, device=loc["dev"])
        acc = []
        for s in range(0, len(days), 8):
            rows, pos = B.rows_of(days[s:s + 8])
            b = loc["decisions"](B, rows, pos + s)
            O, M = loc["outputs"](B, rows, b)
            w, sc = model.head(O - M[b.cell], b.side, efq, b.rv)
            acc.append((w * b.ok, b.ret, b.cost, b.hour, b.day, b.cell))
        w, ret, cost, hour, day, cell = (torch.cat(x) for x in zip(*acc))
        nd = len(days)
        d, _ = SD.grade(w, ret, cost, hour, day, nd * ST.HOURS, nd, efq, None, win=cell)
        model.train()
    return {k: d[k] for k in ("sharpe_win", "sharpe", "eff", "cost_bp", "net_bp")}


def init(fold: int, seed: int) -> None:
    t0 = time.time()
    argv = ["--out", f"gradient_snr_init_{fold}_s{seed}", *job_args(fold, seed)]
    print("train_sharpe_transformer.py " + " ".join(argv), flush=True)
    loc = run_main_until_optimiser(argv)
    model, args = loc["model"], loc["args"]
    st = {k: v.detach().clone() for k, v in model.state_dict().items()}
    panel = step0_panel(loc)
    assert all(torch.equal(v, st[k]) for k, v in model.state_dict().items())
    ref = None
    for d in (GP.STD / GP.sup_name(fold, seed) / "result.json",):
        if d.exists():
            ref = {k: json.loads(d.read_text())["traj"][0][k] for k in panel}
    wm = torch.load(GP.WMD / GP.wm_name(fold, seed) / "last.pt", map_location="cpu", weights_only=False)
    same_kw = wm["pred_kw"] == loc["pred_kw"]
    same_pca = bool(np.array_equal(wm["mu"].numpy(), loc["mu"]) and np.array_equal(wm["W"].numpy(), loc["W"]))
    out = GP.OUTD / "init"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": st, "norm": vars(loc["norm"]), "pred_kw": loc["pred_kw"], "k": loc["k"], "hidden": args.hidden,
                "args": vars(args), "mu": torch.from_numpy(loc["mu"]), "W": torch.from_numpy(loc["W"]),
                "step0_panel": panel, "step0_logged": ref, "wm_pred_kw_equal": same_kw, "wm_pca_equal": same_pca},
               out / f"{fold}_s{seed}.pt")
    rep = {"fold": fold, "seed": seed, "argv": argv, "norm": vars(loc["norm"]), "psd": float(st["psd"]),
           "step0_panel": panel, "step0_logged": ref, "wm_pred_kw_equal": same_kw, "wm_pca_equal": same_pca,
           "seconds": time.time() - t0}
    (out / f"{fold}_s{seed}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


def flatg(params):
    return torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).flatten().double() for p in params])


def cmp(a, b) -> dict:
    return {"cosine": float(a @ b / (a.norm() * b.norm()).clamp_min(1e-300)), "norm_a": float(a.norm()),
            "norm_b": float(b.norm()), "rel_diff": float((a - b).norm() / b.norm().clamp_min(1e-300))}


def test(fold: int) -> None:
    rep = {"fold": fold}
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False             # float32 for the exactness checks
    # ---- (3a) the trainer's own --check-grad: its model, its two days, its one-pass gradient
    cap = {}
    orig_days, orig_sizer = ST.Days, ST.Sizer

    class D2(orig_days):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            cap.setdefault("days", []).append(self)

    class S2(orig_sizer):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            cap["model"] = self

    ST.Days, ST.Sizer = D2, S2
    argv = ["--out", f"gradient_snr_selftest_{fold}", "--check-grad", "--max-days", "8", *job_args(fold, 0), "--days", "1"]
    sys.argv = ["train_sharpe_transformer.py", *argv]
    try:
        ST.main()
    finally:
        ST.Days, ST.Sizer = orig_days, orig_sizer
    model, A = cap["model"], cap["days"][0]
    hp = [*model.lin.parameters(), *model.net.parameters()]
    pp = list(model.pred.parameters())
    ref_pred, ref_head = flatg(pp), flatg(hp)                  # the trainer's one pass (its check-grad's second)
    td = torch.nonzero(A.dcnt > 0, as_tuple=True)[0]
    days = td[:1]                                          # --days 1: two days do not fit one float32 pass
    pr = GP.Probe.__new__(GP.Probe)
    pr.A, pr.td, pr.CH, pr.dev, pr.back, pr.k = A, td, ST.CHUNK, dev, 2, model.pred.out[-1].out_features
    pr.views = torch.arange(GP.VMAX, device=dev)
    norm = GP.make_norm(A, 0, dev)
    head = GP.SizerHead(model, norm, 0.5)
    snap = GP.snapshot([model])

    def probe_grad(**kw):
        for p in pp + hp:
            p.grad = None
        loss, _, _ = pr.sharpe_grad(model.pred, head, days, 0.5, kw.pop("mode", "eval"), True, autocast=False, **kw)
        GP.restore_buffers([model], snap)
        return loss, flatg(pp), flatg(hp)

    loss, gp, gh = probe_grad()
    rows, _ = A.rows_of(days)
    rep["check_grad_trainer"] = {"stock_days": len(rows), "chunks": -(-len(rows) // ST.CHUNK), "probe_loss": loss,
                                 "transformer": cmp(gp, ref_pred), "head": cmp(gh, ref_head)}
    # ---- (3b) more chunks of stock-days, one day a head chunk: the same gradient
    pr.CH = 1000
    orig_hp = GP.head_pass
    GP.head_pass = lambda *a, **k: orig_hp(*a, **{**k, "day_chunk": 1})
    loss2, gp2, gh2 = probe_grad()
    GP.head_pass = orig_hp
    pr.CH = ST.CHUNK
    rep["chunked_vs_trainer"] = {"chunk_stock_days": 1000, "head_day_chunk": 1, "loss": loss2,
                                 "transformer": cmp(gp2, ref_pred), "head": cmp(gh2, ref_head)}
    # ---- (3c) training mode: the three passes against one backward pass, all stock-days in one chunk
    pr.CH = len(rows)
    loss3, gp3, gh3 = probe_grad(mode="train")
    for p in pp + hp:
        p.grad = None
    model.pred.train()
    b = GP.decisions(A, rows, A.rows_of(days)[1])
    o = pr.backbone(model.pred, rows, autocast=False)[b.ri, b.pi]
    side, rv = GP.side_sizer(b, norm)
    model.bn.train()
    w = model.head(o - GP.cell_mean(o, b.cell), side, 0.5, rv)[0] * b.ok
    P = SD.hours((w * b.ret - 0.5 * b.cost * w.abs()).double(), b.per, len(days) * GP.NB)
    one = -P.mean() / (P.std() + 1e-12)
    one.backward()
    GP.restore_buffers([model], snap)
    rep["train_mode_three_pass_vs_one_pass"] = {"loss_three": loss3, "loss_one": float(one),
                                                "transformer": cmp(gp3, flatg(pp)), "head": cmp(gh3, flatg(hp))}
    pr.CH = ST.CHUNK
    # ---- (5) the same draw twice, in bf16 training mode as the probes run
    torch.backends.cuda.matmul.allow_tf32 = True
    for p in pp + hp:
        p.grad = None
    l1, _, _ = pr.sharpe_grad(model.pred, head, days, 0.5, "train", True)
    a1 = flatg(pp)
    GP.restore_buffers([model], snap)
    for p in pp + hp:
        p.grad = None
    l2, _, _ = pr.sharpe_grad(model.pred, head, days, 0.5, "train", True)
    a2 = flatg(pp)
    GP.restore_buffers([model], snap)
    rep["repeat_same_draw_bf16"] = {"loss": [l1, l2], "transformer": cmp(a2, a1)}
    # ---- (4) nothing changed: weights, buffers, the cached data
    rep["weights_buffers_unchanged"] = GP.same([model], snap)
    rep["zero_init_net_last_layer"] = {"net4_weight_abs_sum": float(model.net[4].weight.abs().sum())}
    zero = {n: float(p.grad.abs().sum()) if p.grad is not None else None for n, p in model.net.named_parameters()}
    rep["head_grads_at_init_abs_sum"] = zero
    (GP.OUTD / f"selftest_{fold}_part1.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)
    cap.clear()
    torch.cuda.empty_cache()
    # ---- (6) on the full fold: E's inputs against the dump, C's cell means against the saved head's
    pr = GP.Probe(fold, dev, ST.CHUNK, need_dump=True, wm_seed_dump=0)
    keep, _ = GP.load_dec(fold, 0)
    pred, _ = GP.load_wm(fold, 0, dev)
    pred.eval()
    sums = [float(pr.A.z[:1000].float().sum()), float(pr.A.ret.sum())]
    days = pr.draw_days(12345, 3)
    rows, pos = pr.A.rows_of(days)
    b = GP.decisions(pr.A, rows, pos)
    X = pr.dump_rows(days, b, rows)
    with torch.no_grad():
        O = torch.cat([pr.backbone(pred, rows[s:s + pr.CH])[b.ri[(b.ri >= s) & (b.ri < s + pr.CH)] - s,
                                                          b.pi[(b.ri >= s) & (b.ri < s + pr.CH)]]
                       for s in range(0, len(rows), pr.CH)])
    d16 = (O.half().float() - X).abs()
    xs = ((X - keep["mu"].to(dev)) / keep["sd"].to(dev)).clamp(-10, 10)
    cm = torch.zeros((3 * 32, xs.shape[1]), device=dev).index_add_(0, b.cell, xs)
    cn = torch.bincount(b.cell, minlength=3 * 32)
    cm = (cm / cn.clamp_min(1)[:, None]).half().float().view(3, 32, -1)
    cd = list(keep["cell_days"])
    kept = torch.stack([keep["cell_mean"][cd.index(pr.stems[int(d)])] for d in days]).float().to(dev)
    kn = torch.stack([keep["cell_n"][cd.index(pr.stems[int(d)])] for d in days]).to(dev)
    stems = [pr.stems[int(d)] for d in days]
    rep6 = {"days": stems, "dump_rows": len(X), "decisions": len(b.ri),
            "E_recomputed_vs_dump_forecast": {"max_abs": float(d16.max()), "mean_abs": float(d16.mean()),
                                              "share_equal_f16": float((d16 == 0).float().mean()),
                                              "dump_rms": float(X.square().mean().sqrt())},
            "C_cell_means_vs_saved_head": {"max_abs": float((cm - kept).abs().max()),
                                           "counts_equal": bool(torch.equal(cn.view(3, 32).int(), kn.int()))},
            "days_in_training_span": all(pr.train[0] <= s <= pr.train[1] for s in pr.stems),
            "eligible_days": len(pr.td), "training_days": pr.A.nd}
    # (4) repeated probes: no change to the cached data, the predictor, the head
    snap = GP.snapshot([pred, GP.DecoderHead(keep, 0, 0.5, dev).m])
    rep6["cached_data_unchanged"] = sums == [float(pr.A.z[:1000].float().sum()), float(pr.A.ret.sum())]
    rep6["predictor_unchanged"] = GP.same([pred], snap[:1])
    rep["data"] = rep6
    (GP.OUTD / f"selftest_{fold}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep6, indent=1), flush=True)


if __name__ == "__main__":
    what, fold = sys.argv[1], int(sys.argv[2])
    if what == "init":
        init(fold, int(sys.argv[3]))
    else:
        test(fold)
