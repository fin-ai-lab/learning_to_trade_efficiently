"""Training compute, counted as a run goes, so that performance against FLOPs is a plot of the runs' own files.

The trainers (train_wm_latent.py, ridge_wm_latent.py, train_sharpe_decoder.py, train_sharpe_transformer.py) write
their FLOPs so far beside every point they evaluate. The count is the compute figure's (2 FLOPs
a multiply-add; a pass with a gradient, forward and backward, taken as three forwards) -- of what the run actually
does, not of constants: the number of sequences and of tokens of every pass of the backbone is read as it happens (a
day token, a shifted day's 25 windows and a different number of context days all change it), and its width and depth
are the model's own.

  a backbone pass   train_wm_e2e.Predictor over b sequences of n tokens: per token, layers x (4 w^2 for the
                    attention's projections + 2 w f for its MLP of width f + 2 n w for the attention itself) + the
                    input projection, and the output MLP at every position it is read at -- multiply-adds
  an MLP            the product of every Linear's sizes, a row

Meter: the FLOPs so far by what they were spent on -- "train" (the plots' axis) and "eval" (the grading passes, which
the compute figure leaves out of every arm). A file without a count: None downstream.

Where the counts are written (FLOPs are cumulative training FLOPs; "seconds" is wall time beside them):
  train_wm_latent.py          log.jsonl, a row an evaluation: flops, flops_eval, seconds; last.pt: flops {train, eval}
  ridge_wm_latent.py          pred_<ridge>..npz (--dump): flops, the forward passes of each dumped day; the ridge's
                              npz: flops, all of its forward passes
  train_sharpe_decoder.py     years[y].flops {predictor, forecasts}: what was spent before the decoder (the forecasts
                              of its training days, every copy's, made once); years[y].seeds[k].curve, a point an
                              evaluated step: step, days, decisions, seconds, efq_step (the cost the step trained at),
                              flops_decoder, flops (predictor + forecasts + decoder) and the grade on the test year AT
                              THE FULL COST (sharpe_win = the 15-minute Sharpe, eff = the share traded, ...)
  train_sharpe_transformer.py result.json traj, a point an evaluated step: days, stock_days, decisions, seconds,
                              efq_step, flops_own (this run's steps), flops_init (the training of the --init-from
                              backbone; 0 from scratch), flops (their sum), flops_eval, and the grade; "spent": the
                              same at the end
Not counted anywhere: the encoder's training and the latent cache (shared by every arm), the ridge's solve.

``python flops.py <file> ...`` prints the points of decoder / transformer result files as csv (points() below).
"""
from __future__ import annotations

import json
import sys
import threading

import torch
from torch import nn


def linear_macs(m: nn.Module) -> int:
    """Multiply-adds of one row through every Linear of ``m`` (an MLP)."""
    return sum(x.in_features * x.out_features for x in m.modules() if isinstance(x, nn.Linear))


def predictor_flops(pred, seqs: int, tokens: int, out_tokens: int | None = None) -> float:
    """One forward pass of a train_wm_e2e.Predictor over ``seqs`` sequences of ``tokens`` tokens, its output MLP at
    ``out_tokens`` of them (None: all)."""
    w, layers = pred.inp.out_features, pred.tr.layers
    f = layers[0].linear1.out_features
    per = len(layers) * (4 * w * w + 2 * w * f + 2 * tokens * w) + pred.inp.in_features * w
    return 2.0 * seqs * (tokens * per + (tokens if out_tokens is None else out_tokens) * linear_macs(pred.out))


class Meter:
    """FLOPs so far, by what they were spent on. ``on``: what is being spent on now ("train" / "eval")."""

    def __init__(self, on: str = "train"):
        self.n, self.on, self._lock = {}, on, threading.Lock()

    def add(self, flops: float, on: str | None = None) -> None:
        with self._lock:                                       # --gpus: a thread a replica
            self.n[on or self.on] = self.n.get(on or self.on, 0.0) + float(flops)

    def __getitem__(self, on: str) -> float:
        return self.n.get(on, 0.0)

    def mlp(self, m: nn.Module, rows: int, grad: bool, on: str | None = None) -> None:
        """``rows`` rows through the MLP ``m`` (``grad``: forward and backward)."""
        self.add(2.0 * linear_macs(m) * rows * (3 if grad else 1), on)

    def watch(self, pred) -> "Meter":
        """Count every pass of ``pred`` from now on: three forwards where a gradient is being taken, one where not.
        Tokens: the views it is given (2 k a view for a --local predictor's k segments and their queries) and the
        tokens put between them (forward's ins); positions left out by ``keep`` are counted as read."""
        def hook(m, args, kwargs):
            z = args[0] if args else kwargs["z"]
            b, t = z.shape[:2]
            n = t * (2 * m.segments if m.segments > 1 else 1)
            ins = kwargs.get("ins")
            more = ins[0].shape[1] if ins is not None else 0
            last = kwargs.get("last", 0)
            out = (last * (m.segments if m.segments > 1 else 1) if last else n if m.segments == 1 else n // 2) \
                + (more if kwargs.get("ins_out") else 0)
            self.add(predictor_flops(m, b, n + more, out) * (3 if torch.is_grad_enabled() else 1))

        pred.register_forward_pre_hook(hook, with_kwargs=True)
        return self

    def state(self) -> dict:
        return dict(self.n)

    def load(self, n: dict) -> None:
        self.n = dict(n)


def total(*parts):
    """The sum, or None if a part is not known (a file written before the count existed)."""
    return None if any(p is None for p in parts) else float(sum(parts))


def show(x) -> str:
    return "not counted" if x is None else f"{x:.3g}"


def points(file) -> list[dict]:
    """The points of a result file for a plot of performance against training FLOPs: a train_sharpe_transformer.py
    result.json (its traj) or a train_sharpe_decoder.py json (every year's and seed's curve). ``flops`` is None where
    a part of it was not counted; ``sharpe_win`` is the 15-minute Sharpe after costs, ``traded_pct`` the share of
    windows traded."""
    j, out = json.loads(open(file).read()), []
    runs = [(None, j["args"].get("seed"), j["traj"])] if "traj" in j else [
        (y, s["seed"], s.get("curve", [])) for y, o in j["years"].items() for s in o["seeds"]]
    for year, seed, curve in runs:
        for c in curve:
            if isinstance(c, dict) and "flops" in c:
                out.append({"file": str(file), "year": year, "seed": seed, "step": c["step"], "days": c["days"],
                            "seconds": c["seconds"], "flops": c["flops"],
                            "flops_own": c.get("flops_own", c.get("flops_decoder")), "sharpe_win": c.get("sharpe_win"),
                            "traded_pct": 100 * c["eff"], "net_bp": c["net_bp"]})
    return out


if __name__ == "__main__":
    rows = [r for f in sys.argv[1:] for r in points(f)]
    if rows:
        print(",".join(rows[0]))
        for r in rows:
            print(",".join("" if v is None else f"{v:.6g}" if isinstance(v, float) else str(v) for v in r.values()))


def cap_gpu() -> None:
    """CFWM_GPU_CAP_GB=<GiB>: this process holds at most that much on each GPU (PyTorch's allocator: an out-of-memory
    error beyond it, after it has given back what it only kept) -- a run on a larger card as a smaller one would
    have it, e.g. 78 on a larger card for an 80 GB one. Nothing without the variable."""
    import os

    import torch
    gb = os.environ.get("CFWM_GPU_CAP_GB")
    if not gb or not torch.cuda.is_available():
        return
    for g in range(torch.cuda.device_count()):
        total = torch.cuda.get_device_properties(g).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(gb) * 2 ** 30 / total), g)
    print(f"CFWM_GPU_CAP_GB: at most {float(gb):g} GB on a GPU", flush=True)
