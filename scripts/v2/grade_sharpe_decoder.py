"""Policy heads that are trained, graded on OTHER years than their fold's test year -- how fast a fold's models go
stale. Nothing is fitted here.

    uv run scripts/v2/grade_sharpe_decoder.py --run wml_l15warp1620_p16l8w144_s250k_day_b2t_sh10n10 \
        --name wf5_efq0.5_ridge_ramp0.1_s2000_sharpe_b1_p10_stale --years 2021 2022 2023 2024 --check 2021

A fold's models are fitted on the 5 calendar years before its test year: the encoder, the first stage (the world
model's predictor, or the return model), the return ridge and the policy head (train_sharpe_decoder.py). Here the
same frozen models read a LATER year: the fold's encoder's set 1 of that year (build_view_latents.py --aug shift
--copies 1, the cache every stage's test year is read from), the first stage's features of it (ridge_wm_latent.py
--run RUN --eval Y-01-01 Y-12-31 --dump -> pred_<ridge>_Y-Y.npz), and the policy heads as train_sharpe_decoder.py
--save-models wrote them (<run>_<name>_models.pt: every seed's weights and the constants its inputs were made with --
the features' standardisation, the return ridge, the spread's and volatility's scales, all from the fold's training
years). A year's features are standardised by those constants, clipped, the (day, window) cell's mean removed -- what
the trainer does to its test year's rows (Fold) -- and the year is graded as the trainer grades a test year (grade:
costs of --efq of the quoted spread as the head was trained with, the 15-minute windows' Sharpe first).

--check Y: Y is the fold's own test year and its dump is here: the grades must be the trainer's own (the file's
"test": the 15-minute Sharpe within 0.01), or the script stops.

Writes DATA/v2/sharpe_decoder/<run>_<name>_years.json: per year the ridge's IC, the three rules' panels and every
seed's panel (a file that is there keeps the years it has: the script is called again as more years are dumped).
"""
from __future__ import annotations

import argparse
import json

import torch

import train_sharpe_decoder as D
from causal_fwm import paths


@torch.no_grad()
def year_inputs(S: D.Store, K: dict):
    """The year's rows as a Fold lays out its test year's: xd (f16), side, rv, the ridge's forecast p."""
    dev, k = S.dev, S.x.shape[1]
    mu, sd, coef = (K[a].to(dev).float() for a in ("mu", "sd", "coef"))
    assert k == K["k"] == len(mu), f"the dump has {k} features, the heads read {K['k']}"
    xd = torch.empty((len(S.ret), k), dtype=torch.float16, device=dev)
    for s in range(0, len(S.days), 64):
        e = min(s + 64, len(S.days))
        a, b = int(S.off_np[s]), int(S.off_np[e])
        xs = ((S.x[a:b].to(dev).float() - mu) / sd).clamp(-10, 10)
        cell = (S.day[a:b] - s) * 32 + S.view[a:b]
        c = torch.bincount(cell, minlength=(e - s) * 32).float()
        xs -= (torch.zeros(((e - s) * 32, k), device=dev).index_add_(0, cell, xs) / c.clamp_min(1)[:, None])[cell]
        xd[a:b] = xs.half()
    p = torch.cat([xd[s:s + D.CHUNK].float() @ coef for s in range(0, len(xd), D.CHUNK)])
    tod = S.view.float() / 25
    (m0, s0), (m1, s1) = K["lsv"]
    side = torch.stack([(S.ls - m0) / s0, (S.lv - m1) / s1, tod, tod * tod], 1)
    assert side.shape[1] == K["side"], "heads trained with --stats are not graded here"
    return xd, side, (S.rv / K["rv_med"]).clamp(0.1, 10.0), p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True, help="the policy heads: v2/sharpe_decoder/<run>_<name>_models.pt")
    ap.add_argument("--ridge", default=None, help="the dumps' ridge (default: the one the heads were trained on)")
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--check", type=int, default=None, help="the fold's own test year: the trainer's grades again")
    ap.add_argument("--efq-by", "--dynamic-efq", dest="efq_by", default=None, metavar="DIR", help="efq_table.py's files "
                    "(train_sharpe_decoder.py --efq-by: each decision charged its stock-day's measured share of the "
                    "quoted spread). Default: as the heads were trained -- their table (paths.EFQ when the directory "
                    "they name is another machine's), or a flat share if they had none; 'none': a flat share")
    args = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    to = paths.DATA / "v2" / "sharpe_decoder"
    K = torch.load(to / f"{args.run}_{args.name}_models.pt", map_location="cpu", weights_only=False)
    ridge, efq = args.ridge or K["args"]["ridge"], K["efq"]
    _, efq_by = D.cost_setting(None, args.efq_by, (efq, K["args"].get("efq_by")))   # the heads' own cost unless named
    run_dir = paths.DATA / "v2" / "wm_latent" / args.run
    dst = to / f"{args.run}_{args.name}_years.json"
    out = {"run": args.run, "name": args.name, "ridge": ridge, "fold": K["year"], "efq": efq, "years": {}}
    if dst.exists():                                            # years graded by an earlier call stay
        out["years"] = json.loads(dst.read_text())["years"]
    print(f"{args.run} {args.name}: {len(K['models'])} policy heads of the {K['year']} fold (fitted on the "
          f"{K['args']['train_years']} years before it), costs {efq:g} of the quoted spread"
          + (f" x each stock-day's measured share ({efq_by})" if efq_by else ""), flush=True)
    for year in args.years:
        S = D.Store(run_dir, ridge, dev, only=f"{year}-{year}", efq_by=efq_by)
        assert (S.year == year).all(), f"pred_{ridge}_{year}-{year} holds other years"
        xd, side, rv, p = year_inputs(S, K)
        nd, cell = len(S.days), S.day * 32 + S.view
        ic = D.ic(p, S.ret, cell, nd)

        def panel(w, ref=None):
            return D.grade(w * S.ok, S.ret, S.cost, S.hour, S.day, nd * D.HOURS, nd, efq, ref, win=cell)[0]
        rules = {nm: panel(w) for nm, w in zip(D.RULES, (torch.sign(p), p, p / rv))}
        ref = float((K["scale"] * (p / rv) * S.ok).double().abs().sum())
        seeds = []
        for sd_ in K["models"]:
            model = D.Decoder(K["k"], K["coef"].float(), K["hidden"], True, K["scale"], K["psd"], K["side"]).to(dev)
            model.load_state_dict(sd_)
            model.eval()
            with torch.no_grad():
                w = torch.cat([model(xd[s:s + D.CHUNK].float(), side[s:s + D.CHUNK], efq, rv[s:s + D.CHUNK])
                               for s in range(0, len(xd), D.CHUNK)])
            seeds.append(panel(w, ref))
        out["years"][str(year)] = {"age": year - K["year"], "days": nd, "decisions": len(S.ret), "ic": ic,
                                   "rules": rules, "seeds": seeds}
        print(f"  {year} ({year - K['year']:+d} years after the fold's test year; {nd} days, {len(S.ret):,} decisions): "
              f"the ridge's IC {ic[0]:.4f} (se {ic[1]:.4f}); rule forecast / volatility: 15-minute Sharpe "
              f"{rules[D.RULES[-1]]['sharpe_win']:.2f}", flush=True)
        for i, d in enumerate(seeds):
            print(f"    seed {i}: {D.fmt(d)}", flush=True)
        if year == args.check:
            assert year == K["year"], f"--check {year}: the fold's test year is {K['year']}"
            gap = max(abs(d["sharpe_win"] - t["sharpe_win"]) for d, t in zip(seeds, K["test"]))
            print(f"    --check: against the trainer's own grades of {year}, the largest gap in the 15-minute Sharpe "
                  f"{gap:.2g}", flush=True)
            assert gap < 0.01, "the grades here are not the trainer's"
        S = xd = side = rv = p = None                              # the year leaves the GPU before the next
        torch.cuda.empty_cache()
    dst.write_text(json.dumps(out, indent=1))
    print(f"wrote {dst}", flush=True)


if __name__ == "__main__":
    main()
