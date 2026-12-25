"""Two frozen models' features side by side, as one run's: what a policy head reads when it is given both.

    uv run scripts/v2/concat_features.py --a <run>_sh10n10 --b <run>_supt_sh38n38 --b-ridge ridge_last_hidpc64f \
        --out <run>_catf_sh10n10_supt_sh38n38

The test of whether the world model's forecast and the supervised return model's hidden state hold DIFFERENT
information about what to trade: a policy head on the two together (train_sharpe_decoder.py --run <out> --ridge
ridge_cat), against the head on either alone. Both runs are train_wm_latent.py runs on the same encoder's sets, and
their features are dumped on the same days (ridge_wm_latent.py --eval --dump, on the cache, its copies, the test
year): a dump of --a (pred_<a-ridge><rest>.npz, _x.npy) and the dump of --b with the same <rest> hold the same
sequences in the same order (checked: day, n, row, view), so the features are joined row by row -- --a's columns
first (64 + 64 = 128 for the reported pair). Written under DATA/v2/wm_latent/<out>/ as a run's own files:

    pred_ridge_cat<rest>.npz, _x.npy   the joined dump (flops: the two runs' forward passes added)
    ridge_cat.npz                      mu, sd: the two ridges' joined; coef: one row, the two full-sample ridges'
                                       coefficients joined -- so "the run's ridge" the trainer prints for this run is
                                       the SUM of the two runs' return forecasts (the walked-forward ridge, the
                                       head's warm start, is fitted by the trainer on all 128 columns)
    last.pt                            what the trainer reads of a run: the encoder's set, the training years, and
                                       the training FLOPs (the two runs' added); no weights

A dump that is already joined is skipped, so the script is run again when more years are dumped. --remove-sources:
each pair of dumps is deleted once its joined file is written (the disk of a job that needs them no more).
"""
from __future__ import annotations

import argparse
import re

import numpy as np
import torch

from causal_fwm import paths

CHUNK = 4_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="the first run (its features: the first columns)")
    ap.add_argument("--a-ridge", default="ridge_last")
    ap.add_argument("--b", required=True)
    ap.add_argument("--b-ridge", default="ridge_last_hidpc64f")
    ap.add_argument("--out", required=True, help="the joined run's name")
    ap.add_argument("--ridge", default="ridge_cat")
    ap.add_argument("--remove-sources", action="store_true")
    args = ap.parse_args()
    root = paths.DATA / "v2" / "wm_latent"
    da, db, do = root / args.a, root / args.b, root / args.out
    do.mkdir(parents=True, exist_ok=True)

    if not (do / "last.pt").exists():
        ca, cb = (torch.load(d / "last.pt", map_location="cpu", weights_only=False) for d in (da, db))
        assert ca["enc_name"] == cb["enc_name"], f"two encoders' sets: {ca['enc_name']}, {cb['enc_name']}"
        for k in ("start_date", "split_dates", "days_back"):
            assert ca["args"].get(k) == cb["args"].get(k), f"the runs differ in {k}"
        fl = [c.get("flops", {}).get("train") for c in (ca, cb)]
        torch.save({"enc_name": ca["enc_name"], "args": ca["args"], "parts": [args.a, args.b],
                    "flops": {"train": None if None in fl else fl[0] + fl[1]}}, do / "last.pt")
        ra, rb = np.load(da / f"{args.a_ridge}.npz"), np.load(db / f"{args.b_ridge}.npz")
        np.savez(do / f"{args.ridge}.npz", fracs=np.array([1.0]), mu=np.concatenate([ra["mu"], rb["mu"]]),
                 sd=np.concatenate([ra["sd"], rb["sd"]]), coef=np.concatenate([ra["coef"][-1], rb["coef"][-1]])[None],
                 parts=np.array([f"{args.a}/{args.a_ridge}", f"{args.b}/{args.b_ridge}"]))
        print(f"{args.out}: {args.a} ({len(ra['mu'])} features of {args.a_ridge}) + {args.b} ({len(rb['mu'])} of "
              f"{args.b_ridge}) on {ca['enc_name']}", flush=True)

    pat = re.compile(rf"pred_{re.escape(args.a_ridge)}((?:__\w+?)?_\d{{4}}-\d{{4}})")
    n = 0
    for fa in sorted(da.glob(f"pred_{args.a_ridge}_*.npz")):
        m = pat.fullmatch(fa.stem)
        if not m:
            continue
        rest = m.group(1)
        fb, fo = db / f"pred_{args.b_ridge}{rest}.npz", do / f"pred_{args.ridge}{rest}.npz"
        if fo.exists():
            continue
        assert fb.exists(), f"{args.b} has no {fb.name}"
        pa, pb = np.load(fa), np.load(fb)
        for k in ("day", "n", "row", "view"):
            assert np.array_equal(pa[k], pb[k]), f"{fa.name} and {fb.name}: not the same sequences ({k})"
        xa, xb = (np.load(f.with_name(f"{f.stem}_x.npy"), mmap_mode="r") for f in (fa, fb))
        assert len(xa) == len(xb) == int(pa["n"].sum()) and xa.dtype == xb.dtype == np.float16
        xo = np.lib.format.open_memmap(fo.with_name(f"{fo.stem}_x.npy"), mode="w+", dtype=np.float16,
                                       shape=(len(xa), xa.shape[1] + xb.shape[1]))
        for s in range(0, len(xa), CHUNK):
            xo[s:s + CHUNK, :xa.shape[1]] = xa[s:s + CHUNK]
            xo[s:s + CHUNK, xa.shape[1]:] = xb[s:s + CHUNK]
        xo.flush()
        tmp = fo.with_name(f"tmp_{fo.name}")                    # whole or not there, as ridge_wm_latent.py writes it
        np.savez(tmp, day=pa["day"], n=pa["n"], row=pa["row"], view=pa["view"], flops=pa["flops"] + pb["flops"])
        tmp.rename(fo)
        print(f"  {fo.name}: {len(pa['day'])} days, {len(xa):,} sequences, {xo.shape[1]} features", flush=True)
        del xa, xb, xo, pa, pb
        if args.remove_sources:
            for f in (fa, fb):
                f.with_name(f"{f.stem}_x.npy").unlink()
                f.unlink()
        n += 1
    print(f"{args.out}: {n} dumps joined", flush=True)


if __name__ == "__main__":
    main()
