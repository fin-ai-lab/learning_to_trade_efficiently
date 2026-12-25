"""The gradient-SNR probes' results table, paired comparisons and figures, from the files gradient_snr_probe.py wrote
(DATA/v2/gradient_snr/<fold>/*.npz, *.json). Nothing is recomputed from models: every number is a function of the
saved Gram matrices (gradient_snr_stats.py).

The cost of a Sharpe-loss probe (column cost_level): "dyn", the measured share of each stock-day's quoted spread (the
probes of the reported models; "dyn x0.5": half of it), or a number, a flat share of the quoted
spread. The figures and tables here take the probes at the full cost of ONE of the two: the
measured one, or with CFWM_COST=flat the flat half (plot_flops_shift.py's switch). Probes of a loss with no cost in it
(the latent forecast's error, the rank loss) belong to both.

    uv run scripts/v2/gradient_snr_analyze.py [--folds 2024 2014] [--figs DIR]

Writes DATA/v2/gradient_snr/gradient_snr_results.csv (one row per probe and parameter
group), gradient_snr_blocks.csv (per block: the transformer's layers, the head's layers), gradient_snr_pairs.csv (the
paired comparisons: the same draws' days, the log SNR ratio's delete-one jackknife over draws taken jointly),
gradient_snr_reference_cosine.csv (mean gradients across batch sizes), and the figures (pdf and png) with the
data each is drawn from (csv beside it)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import gradient_snr_stats as GS  # noqa: E402

from causal_fwm import paths  # noqa: E402

OUTD = paths.DATA / "v2" / "gradient_snr"

COST = os.environ.get("CFWM_COST", "dyn")                      # "dyn": the measured cost's probes; "flat": half the spread's
FULL = "dyn" if COST == "dyn" else 0.5                         # the full cost's cost_level


def cost_of(m):
    """A probe's cost: "dyn" (the measured share of each stock-day; "dyn xX": X times it) or the flat share's number."""
    if not m.get("efq_by"):
        return m["efq"]
    return "dyn" if m["efq"] == 1 else f"dyn x{m['efq']:g}"


def full_cost(r) -> bool:
    """A row at the full cost of the setting drawn (or of a loss with no cost in it)."""
    return r["cost_level"] in ("", None, FULL)


COLS = ["fold", "seed", "model", "stage", "checkpoint_id", "checkpoint_step", "cumulative_flops", "stage_fraction",
        "objective", "cost_level", "sampler", "batch_size_days", "batch_size_native", "K", "parameter_group", "n_params",
        "loss_mean", "signal_power", "noise_power", "snr", "nsr", "rho_eff", "signal_ci_low", "signal_ci_high",
        "noise_ci_low", "noise_ci_high", "snr_ci_low", "snr_ci_high", "status", "probe_flops", "grad_mode", "precision",
        "reference_cosine",
        # more
        "condition", "probe", "tag", "base_seed", "head_seed", "signal_se", "noise_se", "signal_group_se",
        "noise_group_se", "R", "rho_eff_ci_low", "rho_eff_ci_high", "snr_db", "mean_sq_norm", "mean_grad_sq_norm",
        "rms_noise_over_mean_norm", "draw_sq_norm_max_over_median", "top3_draws_share_of_sq_norm", "signal_median_of_groups",
        "noise_median_of_groups", "snr_median_of_groups", "snr_without_largest_draw", "snr_without_largest_draw_ci_low",
        "snr_without_largest_draw_ci_high", "status_without_largest_draw", "zero_blocks", "eligible_days", "chunk", "seconds"]
LABEL = {"A": "World model: latent MSE (transformer)", "B": "Supervised: net Sharpe",
         "C": "World Model + Policy Head: head only", "C0": "World Model + Policy Head: head only, before its training", "E": "World Model + Policy Head: Sharpe, unfrozen transformer",
         "P_mse": "Common init: latent MSE", "P_sharpe": "Common init: net Sharpe (fresh head)",
         "F_mse": "World model final: latent MSE (same pass as F_sharpe)",
         "F_sharpe": "World model final: net Sharpe, fresh head",
         "R": "Frozen return model: rank loss of the traded return", "R0": "Common init: rank loss (fresh linear head)",
         "H": "Frozen Return + Policy Head: head only", "H0": "Frozen Return + Policy Head: head only, before its training"}
COLOR = {"A": "#2a78d6", "P_mse": "#2a78d6", "B": "#eb6834", "P_sharpe": "#eb6834", "C": "#1baf7a", "C0": "#1baf7a", "E": "#eda100",
         "F_mse": "#6250d6", "F_sharpe": "#e87ba4", "R": "#2ca02c", "R0": "#2ca02c", "H": "#14532d", "H0": "#14532d"}


def load(folds):
    probes = []
    for f in folds:
        for j in sorted((OUTD / str(f)).glob("*.json")):
            m = json.loads(j.read_text())
            z = np.load(j.with_suffix(".npz"))
            m["_npz"] = z
            m["_file"] = j
            probes.append(m)
    return probes


def bsize(m):
    return m["batch_size_native"] if m["sampler"] == "native" and m.get("batch_size_native") else m["B"]


def rows_of(probes):
    out, blocks = [], []
    for m in probes:
        z = m["_npz"]
        for g, gi in m["groups"].items():
            Q = z[f"gram|{g}|all"]
            s = GS.summarize(Q, bsize(m))
            r = {"fold": m["fold"], "seed": m.get("seed"), "model": m["model"], "stage": m["stage"],
                 "checkpoint_id": m["ckpt"], "checkpoint_step": m.get("checkpoint_step"),
                 "cumulative_flops": m.get("cumulative_flops"), "stage_fraction": m.get("stage_fraction"),
                 "objective": m["objective"], "cost_level": cost_of(m) if "Sharpe" in m["objective"] else "",
                 "sampler": m["sampler"], "batch_size_days": m["B"] if m["sampler"] != "native" else "",
                 "batch_size_native": m.get("batch_size_native") or "", "parameter_group": g, "n_params": gi["n"],
                 "loss_mean": float(np.mean(z["loss"])), "probe_flops": m.get("probe_flops"),
                 "grad_mode": f"exact full-batch gradient; backbone {m.get('mode')}; chunk {m.get('chunk')} stock-days",
                 "precision": m.get("precision"), "condition": m["cond"], "probe": m["name"], "tag": m["tag"],
                 "base_seed": m["base"], "head_seed": m.get("head_seed", ""), "eligible_days": m.get("eligible_days"),
                 "chunk": m.get("chunk"), "seconds": m.get("seconds"),
                 "zero_blocks": ";".join(b for b in gi["blocks"] if np.trace(z[f"gram|{g}|{b}"]) == 0)}
            r |= {k: s.get(k) for k in COLS if k in s}
            r["reference_cosine"] = ""
            gs_, gv_ = GS.groups(Q, 8)                         # robust check, not the primary estimate: the median
            if len(gs_) >= 2:                                  # over 8 disjoint groups of draws (median of means)
                r["signal_median_of_groups"], r["noise_median_of_groups"] = float(np.median(gs_)), float(np.median(gv_))
                r["snr_median_of_groups"] = float(np.median(gs_) / np.median(gv_)) if np.median(gv_) > 0 else ""
            keep = np.sort(np.argsort(np.diag(Q))[:-1])        # sensitivity only: the largest draw left out
            s1 = GS.summarize(Q[np.ix_(keep, keep)], bsize(m))
            r["snr_without_largest_draw"] = s1["snr"]
            r["snr_without_largest_draw_ci_low"], r["snr_without_largest_draw_ci_high"] = s1["snr_ci_low"], s1["snr_ci_high"]
            r["status_without_largest_draw"] = s1["status"]
            dg = np.sort(np.diag(Q))[::-1]                     # heavy tails: a few draws holding the noise
            r["draw_sq_norm_max_over_median"] = float(dg[0] / np.median(dg)) if np.median(dg) > 0 else ""
            r["top3_draws_share_of_sq_norm"] = float(dg[:3].sum() / dg.sum()) if dg.sum() > 0 else ""
            r["rms_noise_over_mean_norm"] = math.sqrt(s["noise_power"] / s["signal_power"]) if s["signal_power"] > 0 \
                and s["noise_power"] > 0 else ""
            out.append(r)
            for b in gi["blocks"]:
                if b == "all":
                    continue
                sb = GS.summarize(z[f"gram|{g}|{b}"], bsize(m))
                blocks.append({"probe": m["name"], "fold": m["fold"], "condition": m["cond"], "checkpoint_id": m["ckpt"],
                               "batch_size_days": m["B"], "parameter_group": g, "block": b,
                               "n_params": gi["blocks"][b][1] - gi["blocks"][b][0]}
                              | {k: sb[k] for k in ("signal_power", "noise_power", "snr", "rho_eff", "signal_ci_low",
                                                    "signal_ci_high", "status")})
    return out, blocks


def paired(Qa, Qb):
    """log(SNR_a / SNR_b) on the same draws (the same seeds: the same days), its delete-one jackknife over the draws
    taken from both together; not identified where either signal is unresolved."""
    sa, sb = GS.summarize(Qa, 1), GS.summarize(Qb, 1)
    out = {"snr_a": sa["snr"], "snr_b": sb["snr"], "status_a": sa["status"], "status_b": sb["status"],
           "S_a": sa["signal_power"], "S_b": sb["signal_power"], "V_a": sa["noise_power"], "V_b": sb["noise_power"]}
    if sa["status"] != "resolved" or sb["status"] != "resolved":
        out["verdict"] = "not identified (a signal unresolved)"
        return out
    Sa, Va = GS.jackknife(Qa)
    Sb, Vb = GS.jackknife(Qb)
    lr = math.log(sa["snr"] / sb["snr"])
    if not ((Sa > 0) & (Sb > 0)).all():
        out |= {"log_ratio": lr, "verdict": "ratio interval not identified (a leave-one-out signal <= 0)"}
        return out
    x = np.log(Sa / Va) - np.log(Sb / Vb)
    se = math.sqrt((len(x) - 1) / len(x) * ((x - x.mean()) ** 2).sum())
    lo, hi = lr - GS.Z95 * se, lr + GS.Z95 * se
    out |= {"log_ratio": lr, "log_ratio_se": se, "ratio": math.exp(lr), "ratio_ci_low": math.exp(lo),
            "ratio_ci_high": math.exp(hi), "verdict": "a higher" if lo > 0 else "b higher" if hi < 0 else
            "indistinguishable"}
    return out


def pairs_of(probes):
    """Paired comparisons within a fold: probes at the same batch size, sampler, cost and seed base share their first
    draws' days (draw k's seed is base + k), so two probes are compared on their common first min(K_a, K_b) draws.
    Of several probes of a condition, the one with the most draws."""
    by = {}
    for m in probes:
        k = (m["fold"], m["B"], m["base"], m["sampler"], cost_of(m))
        if m["cond"] not in by.setdefault(k, {}) or m["K"] > by[k][m["cond"]]["K"]:
            by[k][m["cond"]] = m
    plan = [("A", "transformer", "B", "transformer", "predictive vs economic supervision, same block (final checkpoints)"),
            ("P_mse", "transformer", "P_sharpe", "transformer", "MSE vs Sharpe at the common initialisation"),
            ("A", "transformer", "E", "transformer", "MSE vs Sharpe at the same world-model checkpoint"),
            ("F_mse", "transformer", "F_sharpe", "transformer", "MSE vs Sharpe (fresh head), world model final, same pass"),
            ("F_sharpe", "transformer", "B", "transformer", "Sharpe, fresh head: world model's transformer vs supervised's"),
            ("E", "transformer", "B", "transformer", "Sharpe in the transformer: world model's vs supervised's"),
            ("C", "head", "B", "head", "head only: policy head vs supervised's head"),
            ("C", "head", "B", "all", "system: policy head vs all of the supervised's parameters"),
            ("C0", "head", "P_sharpe", "head", "start of training, head only: policy head vs supervised's fresh head"),
            ("C0", "head", "P_sharpe", "all", "start of training, system: policy head vs all of the supervised's"),
            ("C", "head", "E", "head", "head: dumped vs recomputed forecasts (should agree)")]
    out = []
    for key, ms in by.items():
        for a, ga, b, gb, what in plan:
            x, y = ms.get(a), ms.get(b)
            if x is None or y is None or ga not in x["groups"]:
                continue
            if gb == "all":
                if "head" not in y["groups"] or "transformer" not in y["groups"]:
                    continue
                Qy = y["_npz"]["gram|transformer|all"] + y["_npz"]["gram|head|all"]
            elif gb in y["groups"]:
                Qy = y["_npz"][f"gram|{gb}|all"]
            else:
                continue
            if a[0] in "PF" and b[0] in "PF" and x.get("seed") != y.get("seed"):
                continue
            m = min(x["K"], y["K"])
            sx, sy = x["_npz"]["seeds"][:m], y["_npz"]["seeds"][:m]
            if not np.array_equal(sx, sy):
                continue
            r = paired(x["_npz"][f"gram|{ga}|all"][:m, :m], Qy[:m, :m])
            out.append({"fold": key[0], "B": key[1], "base": key[2], "K": m, "sampler": key[3], "efq": key[4],
                        "a": f"{a}:{x['ckpt']}:{ga} (K {x['K']})", "b": f"{b}:{y['ckpt']}:{gb} (K {y['K']})",
                        "comparison": what} | r)
    return out


def ref_cosines(probes):
    """cos(E g_B, E g_Bref) with bias-corrected norms: <mean_B, mean_ref> / sqrt(S_B S_ref), the two probes on
    independent draws (different bases). Bref: the largest batch probed for that condition and checkpoint."""
    import torch
    out = []
    groups = {}
    for m in probes:
        f = m["_file"].with_name(m["name"] + "_mean.pt")
        if f.exists() and m["sampler"] == "whole":
            groups.setdefault((m["fold"], m["cond"], m["ckpt"], cost_of(m)), []).append((m, f))
    for key, ms in groups.items():
        ms.sort(key=lambda t: t[0]["B"])
        ref, rf = ms[-1]
        R = torch.load(rf)
        for m, f in ms[:-1]:
            if m["base"] == ref["base"]:
                continue
            M = torch.load(f)
            for g in M:
                Sa = GS.s_v(m["_npz"][f"gram|{g}|all"])[0]
                Sr = GS.s_v(ref["_npz"][f"gram|{g}|all"])[0]
                dot = float(M[g].double() @ R[g].double())
                cos = dot / math.sqrt(Sa * Sr) if Sa > 0 and Sr > 0 else float("nan")
                out.append({"fold": key[0], "condition": key[1], "checkpoint_id": key[2], "efq": key[3], "group": g,
                            "B": m["B"], "B_ref": ref["B"], "dot": dot, "S_B": Sa, "S_ref": Sr,
                            "reference_cosine": cos, "note": "bias-corrected norms; unresolved if a signal <= 0"})
    return out


def write(rows, f):
    if not rows:
        return
    keys = list(rows[0])
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(f, "w", newline="") as h:
        w = csv.DictWriter(h, keys)
        w.writeheader()
        w.writerows(rows)


WHAT = {  # (condition, parameter group) -> plain words: what is differentiated, at which model
    ("A", "transformer"): "World model's predictor",
    ("P_mse", "transformer"): "Before training: trained to forecast the next latents (world model)",
    ("P_sharpe", "transformer"): "Before training: trained to trade (supervised)",
    ("P_sharpe", "head"): "Before training: trained to trade (supervised), output layer only",
    ("B", "transformer"): "Supervised model, whole transformer",
    ("B", "head"): "Supervised model, output layer only",
    ("C", "head"): "Policy head on the frozen predictor",
    ("C0", "head"): "Before training: policy head on the frozen predictor",
    ("E", "transformer"): "Predictor, if unfrozen under the policy head",
    ("E", "head"): "Policy head, its forecasts recomputed",
    ("F_mse", "transformer"): "World model's predictor (same pass as the fresh trading head)",
    ("F_sharpe", "transformer"): "World model's predictor under a fresh trading head",
    ("F_sharpe", "head"): "Fresh trading head on the world model's predictor",
}
LOSS = {"latent MSE": "error of the latent forecast (MSE)", "net Sharpe (15-minute windows)": "Sharpe after costs"}


def plain(r, fold=True) -> str:
    w = WHAT.get((r["condition"], r["parameter_group"]), f"{r['condition']} {r['parameter_group']}")
    lo = LOSS.get(r["objective"], r["objective"])
    c = r.get("cost_level")
    if lo == "Sharpe after costs" and c not in ("", None) and not isinstance(c, str) and float(c) == 0:
        lo = "Sharpe without costs"
    return f"{w}: {lo}" + (f" (fold {r['fold']})" if fold else "")


def figures(rows, figs: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "legend.frameon": False})
    figs.mkdir(parents=True, exist_ok=True)
    num = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else np.format_float_positional(v, precision=8, trim="-"))

    def plain_log(ax, axis="both"):
        for a in ([ax.xaxis, ax.yaxis] if axis == "both" else [ax.xaxis] if axis == "x" else [ax.yaxis]):
            lo_, hi_ = a.get_view_interval()
            few = hi_ > 0 and lo_ > 0 and math.log10(hi_ / lo_) < 1.5      # a short range: 1, 2, 5 a decade
            a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0) if few else (1.0,)))
            a.set_major_formatter(num)
            a.set_minor_formatter(NullFormatter())

    def save(fig, stem):
        for ext in ("pdf", "png"):
            fig.savefig(figs / f"{stem}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)

    def main_group(r):
        return (r["condition"] in ("A", "P_mse", "P_sharpe", "B", "E", "F_mse", "F_sharpe")
                and r["parameter_group"] == "transformer") or (r["condition"] == "C" and r["parameter_group"] == "head")

    # the headline: SNR at 128 whole days by the fold's test year, start and end of training
    lines = [("P_mse", "transformer", "World model, start of training", "#2a78d6", "-", "s"),
             ("A", "transformer", "World model, end of training", "#2a78d6", "--", "o"),
             ("P_sharpe", "transformer", "Supervised, start of training", "#eb6834", "-", "s"),
             ("B", "transformer", "Supervised, end of training", "#eb6834", "--", "o"),
             ("C", "head", "Policy head, end of training", "#1baf7a", "--", "D")]
    by = {}
    for r in rows:                                             # seed 0, 128 whole days, full cost, the seed base 1000;
        if not (r["sampler"] == "whole" and r["batch_size_days"] == 128 and str(r["seed"]) == "0"   # the most draws
                and full_cost(r) and r["base_seed"] == 1000
                and str(r.get("head_seed", 0) or 0) == "0"):
            continue
        key = (r["fold"], r["condition"], r["parameter_group"])
        if key not in by or r["K"] > by[key]["K"]:
            by[key] = r
    if by:
        fs = 9
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        data = []
        for c, g, lab, col, ls, mk in lines:
            rs = sorted([r for (f, c_, g_), r in by.items() if c_ == c and g_ == g], key=lambda r: r["fold"])
            if not rs:
                continue
            x = np.array([r["fold"] for r in rs], float)
            res = np.array([r["status"] == "resolved" for r in rs])
            y = np.array([r["snr"] if r["status"] == "resolved" else r["snr_ci_high"] for r in rs], float)
            lo = np.array([r["snr_ci_low"] if r["status"] == "resolved" else np.nan for r in rs], float)
            hi = np.array([r["snr_ci_high"] for r in rs], float)
            ax.plot(x, y, ls, color=col, lw=1.6, label=lab, marker=mk, ms=5.5, mfc=col)
            if (~res).any():                                   # unresolved: hollow, at the upper bound
                ax.plot(x[~res], y[~res], mk, ms=7, mfc="white", color=col, mew=1.4, zorder=3)
            ax.errorbar(x[res], y[res], yerr=[y[res] - lo[res], hi[res] - y[res]], fmt="none", ecolor=col,
                        capsize=2.5, lw=1)
            for r in rs:
                data.append({"line": lab, "test_year": r["fold"], "snr": r["snr"], "snr_ci_low": r["snr_ci_low"],
                             "snr_ci_high": r["snr_ci_high"], "status": r["status"], "signal_power": r["signal_power"],
                             "noise_power": r["noise_power"], "rho_eff_days": r["rho_eff"], "K": r["K"],
                             "probe": r["probe"]})
        ax.axhline(1.0, color="#8a8984", ls=":", lw=1.2)
        ax.set_yscale("log")
        plain_log(ax, "y")
        years = sorted({r["fold"] for r in by.values()})
        ax.set_xticks(range(min(years), max(years) + 1))
        ax.set_xlim(min(years) - 0.5, max(years) + 0.5)
        ax.set_xlabel("Test year of the fold (the probes use its five training years)", fontsize=fs)
        ax.set_ylabel("Gradient signal-to-noise ratio\n(batches of 128 whole trading days)", fontsize=fs)
        ax.tick_params(labelsize=fs)
        ax.grid(True, which="major", color="#e4e3df", lw=0.6)
        ax.legend(fontsize=fs, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        ax.text(1.02, 0.42, "World model and its policy head:\nerror of the latent forecast (MSE)\nfor the "
                "predictor, Sharpe after\ncosts for the head.\nSupervised: Sharpe after costs.\n\nBars: 95% "
                "intervals over\nrandom batches. Hollow: signal\nnot resolved (marker at the\nupper bound). "
                "Dotted: SNR = 1.\nSeed 0.", transform=ax.transAxes, fontsize=fs, va="top", color="#52514e")
        fig.tight_layout()
        save(fig, "gradient_snr_by_year")
        write(data, figs / "gradient_snr_by_year.csv")

    # (b) SNR and noise power against the batch size (whole days, full cost), a column per fold
    sweep = [r for r in rows if r["sampler"] == "whole" and main_group(r) and full_cost(r)]
    folds = sorted({r["fold"] for r in sweep})
    if sweep:
        fig, axes = plt.subplots(2, len(folds), figsize=(4.4 * len(folds), 7.0), squeeze=False)
        data, handles = [], {}
        for j, f in enumerate(folds):
            for c in ("P_mse", "P_sharpe", "A", "F_mse", "F_sharpe", "B", "E", "C"):
                for ck in sorted({r["checkpoint_id"] for r in sweep if r["fold"] == f and r["condition"] == c}):
                    rs = sorted([r for r in sweep if r["fold"] == f and r["condition"] == c and r["checkpoint_id"] == ck],
                                key=lambda r: r["batch_size_days"])
                    if not rs:
                        continue
                    lab = plain(rs[0], fold=False)
                    x = np.array([r["batch_size_days"] for r in rs], float)
                    mk = "s" if c[0] in "PF" else "o"
                    res = np.array([r["status"] == "resolved" for r in rs])
                    snr = np.array([r["snr"] if r["status"] == "resolved" else np.nan for r in rs], float)
                    lo = np.array([r["snr_ci_low"] if r["status"] == "resolved" else np.nan for r in rs], float)
                    hi = np.array([r["snr_ci_high"] for r in rs], float)
                    ax = axes[0, j]
                    if res.sum() > 1:
                        ax.plot(x[res], snr[res], "-", color=COLOR[c], lw=1.5, alpha=0.8)
                    h = ax.errorbar(x[res], snr[res], yerr=[snr[res] - lo[res], hi[res] - snr[res]], fmt=mk, ms=5,
                                    color=COLOR[c], capsize=2, lw=1)
                    if (~res).any():                           # unresolved: the upper bound alone, a hollow marker
                        ax.plot(x[~res], hi[~res], "v", mfc="white", color=COLOR[c], ms=6)
                    V = np.array([r["noise_power"] for r in rs], float)
                    axes[1, j].plot(x, V, "-" + mk, color=COLOR[c], lw=1.5, ms=5)
                    handles.setdefault(lab, h)
                    for r in rs:
                        data.append({"what": plain(r)} | {k: r[k] for k in (
                            "fold", "condition", "checkpoint_id", "parameter_group", "batch_size_days", "K",
                            "signal_power", "noise_power", "snr", "snr_ci_low", "snr_ci_high", "rho_eff", "status")})
            for i, yl in enumerate(("Signal-to-noise ratio of the gradient", "Noise power of the gradient")):
                ax = axes[i, j]
                ax.set_xscale("log", base=2)
                ax.set_yscale("log")
                ax.xaxis.set_major_formatter(num)
                ax.xaxis.set_minor_formatter(NullFormatter())
                plain_log(ax, "y")
                ax.set_xlabel("Batch size (whole trading days)")
                ax.set_ylabel(yl)
                ax.grid(True, which="major", color="#e4e3df", lw=0.6)
            ax = axes[0, j]                                    # slope 1: the ratio doubling with the batch
            x0, x1 = ax.get_xlim()
            y0 = ax.get_ylim()[0] * 1.3
            ax.plot([x0 * 1.05, x1 / 1.05], [y0, y0 * x1 / x0 / 1.05 ** 2], "--", color="#8a8984", lw=0.9)
            ax.set_xlim(x0, x1)
            plain_log(ax, "y")
            axes[0, j].set_title(f"Fold {f}: its training years", fontsize=9)
        fig.legend(list(handles.values()), list(handles.keys()), loc="upper left", bbox_to_anchor=(1.0, 0.98),
                   fontsize=8, title="Parameters differentiated: loss", title_fontsize=8, alignment="left")
        fig.text(1.0, 0.30, "Squares: before training. Circles: end of training.\n"
                 "Hollow triangles: the signal is not resolved\n(its interval reaches zero); the marker is\n"
                 "the upper bound of the ratio, not an estimate.\nBars: 95% intervals over the random batches\n"
                 "(delete-one jackknife). Grey dashed line: a ratio\nthat doubles when the batch doubles, which\n"
                 "is what independent days would give.",
                 fontsize=7.5, color="#52514e", va="top", ha="left")
        fig.tight_layout()
        save(fig, "gradient_snr_vs_batch_size")
        write(data, figs / "gradient_snr_vs_batch_size.csv")

    # components: signal and noise power with intervals, 128 days, every model and checkpoint
    comp = [r for r in rows if r["batch_size_days"] == 128 and r["sampler"] == "whole"]
    if comp:
        comp.sort(key=lambda r: (r["fold"], ("P_mse", "P_sharpe", "A", "F_mse", "F_sharpe", "E", "C", "B").index(
            r["condition"]) if r["condition"] in ("P_mse", "P_sharpe", "A", "F_mse", "F_sharpe", "E", "C", "B") else 9,
            r["parameter_group"], str(r["checkpoint_id"]), str(r["cost_level"])))
        fig, axes = plt.subplots(1, 2, figsize=(16, 0.34 * len(comp) + 1.6), gridspec_kw={"wspace": 0.08})
        y = np.arange(len(comp))[::-1]
        seed = {str(r["seed"]) for r in comp}
        names = [plain(r) + (f", seed {r['seed']}" if len(seed) > 1 else "") for r in comp]
        for ax, k, lab in ((axes[0], "signal", "Signal power:\nsquared length of the mean gradient"),
                           (axes[1], "noise", "Noise power:\nmean squared deviation of a batch's gradient")):
            v = np.array([r[f"{k}_power"] for r in comp], float)
            lo = np.array([r[f"{k}_ci_low"] for r in comp], float)
            hi = np.array([r[f"{k}_ci_high"] for r in comp], float)
            for i, r in enumerate(comp):
                col = COLOR[r["condition"]]
                ax.plot([max(lo[i], abs(v[i]) * 1e-3, 1e-30), hi[i]], [y[i], y[i]], color=col, lw=1.2)
                full = k == "noise" or r["status"] == "resolved"
                ax.plot(abs(v[i]) if v[i] != 0 else 1e-30, y[i], "o" if v[i] > 0 else "x", color=col, ms=5,
                        mfc=col if full else "white")
            ax.set_xscale("log")
            plain_log(ax, "x")
            ax.set_xlabel(lab)
            ax.grid(True, axis="x", color="#e4e3df", lw=0.6)
            ax.set_ylim(-0.7, len(comp) - 0.3)
        axes[0].set_yticks(y, names, fontsize=8)
        axes[1].set_yticks(y, [""] * len(y))
        fig.suptitle("Gradient signal and noise, batches of 128 whole trading days (95% intervals)", fontsize=9)
        fig.text(0.5, -0.01, "Hollow circle: signal not resolved (its interval reaches zero). x: the estimate is zero or "
                 "below (its size is shown). The two losses' gradients have different units: compare ratios, not "
                 "powers, across losses.", fontsize=7.5, color="#52514e", ha="center", va="top")
        fig.tight_layout()
        save(fig, "gradient_snr_components")
        write([{"what": n} | {k: r[k] for k in ("fold", "condition", "checkpoint_id", "parameter_group", "cost_level",
                                                "signal_power", "signal_ci_low", "signal_ci_high", "noise_power",
                                                "noise_ci_low", "noise_ci_high", "status")} for n, r in zip(names, comp)],
              figs / "gradient_snr_components.csv")

    # over training: the transformer's effective noise scale at the checkpoints there are, against training FLOPs
    tr = [r for r in rows if r["parameter_group"] == "transformer" and r["batch_size_days"] == 128
          and r["sampler"] == "whole" and full_cost(r)
          and r["condition"] in ("P_mse", "A", "P_sharpe", "B")]
    if tr:
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        data, seen = [], set()
        for c, lab in (("P_mse", "Trained to forecast the next latents (world model): error of the latent forecast (MSE)"),
                       ("A", "Trained to forecast the next latents (world model): error of the latent forecast (MSE)"),
                       ("P_sharpe", "Trained to trade (supervised): Sharpe after costs"),
                       ("B", "Trained to trade (supervised): Sharpe after costs")):
            for r in [r for r in tr if r["condition"] == c]:
                x = max(float(r["cumulative_flops"] or 0), 1e14) / 1e15                   # petaFLOPs
                col = COLOR[c]
                mk = "o" if c in ("A", "P_mse") else "s"
                l_ = None if lab in seen else lab
                seen.add(lab)
                if r["status"] == "resolved":
                    ax.errorbar([x], [r["rho_eff"]], yerr=[[r["rho_eff"] - r["rho_eff_ci_low"]],
                                                           [r["rho_eff_ci_high"] - r["rho_eff"]]],
                                fmt=mk, color=col, capsize=2, ms=5, label=l_)
                else:
                    ax.plot([x], [r["rho_eff_ci_low"]], "^", mfc="white", color=col, ms=7, label=l_)
                yv = r["rho_eff"] if r["status"] == "resolved" else r["rho_eff_ci_low"]
                ax.annotate(f"fold {r['fold']}", (x, yv), xytext=(7, -11 if r["fold"] == 2014 else 4),
                            textcoords="offset points", fontsize=7, color="#52514e")
                data.append({"what": plain(r)} | {k: r[k] for k in (
                    "fold", "condition", "checkpoint_id", "cumulative_flops", "rho_eff", "rho_eff_ci_low",
                    "rho_eff_ci_high", "status")})
        ax.set_xscale("log")
        ax.set_yscale("log")
        plain_log(ax)
        ax.set_xlabel("Training compute of the stage so far (petaFLOPs; before training drawn at 0.1)")
        ax.set_ylabel("Effective noise scale (trading days)")
        ax.grid(True, color="#e4e3df", lw=0.6)
        ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.2))
        fig.text(0.0, -0.42, "Only two checkpoints exist: before training (rebuilt exactly) and the end of training.\n"
                 "Effective noise scale = batch size x noise power / signal power; lower is less noisy. "
                 "Hollow: lower bound only.", fontsize=7.5, color="#52514e", va="top", transform=ax.transAxes)
        fig.tight_layout()
        save(fig, "gradient_snr_over_training")
        write(data, figs / "gradient_snr_over_training.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[2024, 2014, 2023, 2022, 2021])
    ap.add_argument("--figs", default=None)
    args = ap.parse_args()
    probes = load([f for f in args.folds if (OUTD / str(f)).is_dir()])
    rows, blocks = rows_of(probes)
    cos = ref_cosines(probes)
    for c in cos:                                              # the reference cosine into the main table
        for r in rows:
            if (r["fold"], r["condition"], r["checkpoint_id"], r["parameter_group"], r["batch_size_days"]) == \
                    (c["fold"], c["condition"], c["checkpoint_id"], c["group"], c["B"]) and r["cost_level"] in ("", c["efq"]):
                r["reference_cosine"] = c["reference_cosine"]
    rows = [{k: r.get(k, "") for k in COLS} for r in rows]
    write(rows, OUTD / "gradient_snr_results.csv")
    write(blocks, OUTD / "gradient_snr_blocks.csv")
    write(pairs_of(probes), OUTD / "gradient_snr_pairs.csv")
    write(cos, OUTD / "gradient_snr_reference_cosine.csv")
    figures(rows, Path(args.figs) if args.figs else OUTD / "figures")
    print(f"{len(probes)} probes, {len(rows)} rows -> {OUTD / 'gradient_snr_results.csv'}")


if __name__ == "__main__":
    main()
