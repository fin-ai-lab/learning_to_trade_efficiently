# Learning to Trade Efficiently with Financial World Models

[Paper (arXiv:2612.41421)](https://arxiv.org/abs/2612.41421) | [Blog post](https://fin-ai-lab.github.io/learning_efficiently_website/)

Code of the paper: three ways to turn 15-minute views of a stock's order book into trades, compared at equal data
and by training compute.

| arm | first stage | second stage |
|---|---|---|
| **World Model** | a causal transformer that forecasts the next view's latent (no return in its loss) | a policy head on the forecast, trained on the Sharpe ratio after costs |
| **Frozen Return** | the same transformer trained to rank the next window's traded return, then frozen | the same policy head on its hidden state |
| **Supervised (Sharpe)** | none | the same transformer sizing the trades itself, trained end to end on the Sharpe ratio after costs |

All three read the same frozen encoder's latents. Universe: NYSE / AMEX / Nasdaq common stocks at $5 or more.
Walk-forward: every model of a fold is trained on 5 calendar years and graded on the year after; 2014 is the
validation year (every setting was chosen on it), 2015-2024 are the test years.

The repository holds the code alone. The market data it reads is licensed and is not here; neither are trained
models or result files. "Data" below says what is needed and how the inputs are built from it.

## Install

```bash
uv sync                    # Python 3.12; PyTorch from the CUDA 12.8 wheel index (pyproject.toml)
uv run pytest -q           # the unit tests; none needs data or a GPU
uv sync --extra wrds       # only for scripts/v2/pull_wrds_spreads.py (psycopg2)
```

[stable-finance](https://github.com/galilai-group/stable-finance) (the 1 Hz record format, the day store, the
session preprocessing) is installed from its public repository at a pinned commit. Training needs a CUDA GPU; the
reported runs used one 80 GB GPU a run. The figures and the financial report run on a CPU.

## Layout

| path | what |
|---|---|
| `causal_fwm/` | the package: `paths.py` (where the data lives), the view builder, the encoder |
| `scripts/build_universe.py`, `scripts/build_daystore_direct.py`, `scripts/build_market_1hz.py` | the universe, its day store (one file a day, every stock's quotes and trades), the hedge's series |
| `scripts/v2/` | the pipeline, the cost table, the grading, the gradient-SNR measurements, the figures |
| `scripts/run_fold.sh` | one fold, start to finish, with every reported option spelled out |
| `scripts/draw_figures.sh` | every figure and table of the paper from the result files |
| `scripts/financial/` | the portfolio analysis of the trades (its own README) |
| `scripts/paper/` | the architecture figure |
| `plots/style.py` | the figures' common style |
| `tests/` | unit tests |

## Data

`causal_fwm/paths.py` names every location; each is an environment variable, and the defaults sit under `data/`.

| variable | what | default |
|---|---|---|
| `CFWM_DATA` | everything the pipeline writes: encoders, sets, models, grades | `data/` |
| `CFWM_RAW` | raw 1 Hz quote-and-trade snapshots, `<year>/<month>/<date>.parquet` (licensed) | `DATA/raw_1hz` |
| `CFWM_CRSP` | CRSP daily stock files, `dsf_v2_<year>.parquet`, `stksecurityinfohist.parquet` (licensed) | `DATA/crsp` |
| `CFWM_WRDS` | the pulls from WRDS Intraday Indicators, `spreads_<year>.parquet` (licensed) | `DATA/wrds_iid` |
| `CFWM_MINUTE_BARS` | one-minute trade bars, `<yyyy>/<mm>/<date>.csv.gz`: the liquid sample's filter (licensed) | `DATA/minute_bars` |
| `CFWM_UNIVERSE` | the universe: `metadata.parquet`, `1Hz_daystore/` | `DATA/universe` |
| `CFWM_DAYSTORE` | the 1 Hz day store the models read | `UNIVERSE/1Hz_daystore` |
| `CFWM_EFQ` | the cost table, `efq_<year>.parquet` | `WRDS/efq` |

The inputs are built once, in this order:

```bash
uv run scripts/build_universe.py                                # CRSP + the raw snapshots -> metadata.parquet
uv run scripts/build_daystore_direct.py --start 2009-01 --end 2024-12 --workers 8     # -> the day store
uv run scripts/build_market_1hz.py                              # VTI's 1 Hz mid-quote: what every trade is hedged with
uv run scripts/v2/pull_wrds_spreads.py                          # read-only; the WRDS account from ~/.pgpass
uv run scripts/v2/efq_table.py                                  # -> CFWM_EFQ/efq_<year>.parquet (the cost table)
```

What the pipeline writes under `CFWM_DATA`: `v2/lejepa15/` (encoders), `v2/view_latents/` (sets), `v2/wm_latent/`
(predictors and return models), `v2/sharpe_decoder/` (policy heads and their grades), `v2/sharpe_transformer/`
(supervised runs), `v2/positions/` (the trades), `v2/gradient_snr/`, `v2/financial/`.

## The pipeline

```bash
scripts/run_fold.sh 2009 2013            # the validation fold: trained on 2009-2013, graded on 2014
scripts/run_fold.sh 2019 2023 1          # the last fold, first-stage seed 1
DRY=1 scripts/run_fold.sh 2009 2013      # print the command lines, run nothing
STAGES="wm frozen" scripts/run_fold.sh 2009 2013      # only these stages (encoder sets wm frozen both sup)
```

`scripts/run_fold.sh` is the reported configuration with every option written out. Each program's own defaults are
the same configuration with the 2014 fold's dates, so the lines below, condensed, are that fold; another fold
passes its own dates and names and nothing else. Which data a run reads (`--enc`, `--copies`, `--pool`) is always
named on the command line.

```bash
E=lejepa15_warp_0913_p16l8w144_s250k; B=wml_l15warp0913_p16l8w144_s250k_day_b2t
C="--copies shift2 shift3 shift4"; P10="--pool shift5 shift6 shift7 shift8 shift9 shift10"
P38="--pool $(printf 'shift%d ' $(seq 5 38))"; TR="2009-01-01 2013-12-31"; TE="2014-01-01 2014-12-31"

# 1. the encoder of one 15-minute view (LeJEPA on pairs of time-warped copies of a window), then frozen
uv run scripts/v2/train_lejepa15.py --out $E --patch 16 --layers 8 --width 144
# 2. shifted sets of its latents: in set i every day's 15-minute windows start 1-899 s after the grid's.
#    38 sets of the training years; of the test year, set 1 alone
uv run scripts/v2/build_view_latents.py --enc $E --aug shift --build gpu --copies $(seq 1 38) --end 2013-12-31
uv run scripts/v2/build_view_latents.py --enc $E --aug shift --build gpu --copies 1 --start 2014-01-01

# World Model: the predictor, 10 passes over sets 1-10 ...
uv run scripts/v2/train_wm_latent.py --enc ${E}__shift1 --out ${B}_sh10n10 --days-back 2 $C $P10
# ... the return ridge on its forecast and the forecast of every window of the ten sets and of the test year ...
uv run scripts/v2/ridge_wm_latent.py --run ${B}_sh10n10 $C
uv run scripts/v2/ridge_wm_latent.py --run ${B}_sh10n10 --eval $TR --dump          # set 1
for s in shift{2..10}; do uv run scripts/v2/ridge_wm_latent.py --run ${B}_sh10n10 --eval $TR --dump --no-ic --cache $s; done
uv run scripts/v2/ridge_wm_latent.py --run ${B}_sh10n10 --eval $TE --dump
# ... and the policy head on the ten sets (three seeds), graded on 2014
uv run scripts/v2/train_sharpe_decoder.py --run ${B}_sh10n10 --test-years 2014 $C $P10

# Frozen Return: the same transformer ranking the traded return, 38 passes over the 38 sets; the head reads the
# first 64 principal coordinates of its last hidden state, computed in float32 (file names with an f; the ridge /
# dump lines as above with these --feats)
uv run scripts/v2/train_wm_latent.py --enc ${E}__shift1 --out ${B}_supt_sh38n38 --sup --label traded \
    --epochs 38 --cell-size 128 --days-back 2 $C $P38
uv run scripts/v2/ridge_wm_latent.py --run ${B}_supt_sh38n38 --feats hidpc --pcs 64 --precision full $C
uv run scripts/v2/train_sharpe_decoder.py --run ${B}_supt_sh38n38 --ridge ridge_last_hidpc64f --test-years 2014 $C $P10

# both feature sets under one policy head
uv run scripts/v2/concat_features.py --a ${B}_sh10n10 --b ${B}_supt_sh38n38 --b-ridge ridge_last_hidpc64f \
    --out ${B}_catf_sh10n10_supt_sh38n38
uv run scripts/v2/train_sharpe_decoder.py --run ${B}_catf_sh10n10_supt_sh38n38 --ridge ridge_cat --test-years 2014 $C $P10

# Supervised (Sharpe): from scratch on all 38 sets, 2,960 steps of 16 days
uv run scripts/v2/train_sharpe_transformer.py --enc ${E}__shift1 --out ${B}_fl_scratchshr10_p38_d16_lr2p5e-4_s2960_dyn_r50 \
    --train $TR --test $TE --copies shift2 shift3 --pool $(printf 'shift%d ' $(seq 4 38))
```

Three first-stage seeds a fold on the fold's one encoder (`--seed`; runs `_seed1`, `_seed2`, supervised `_s1`,
`_s2`), three policy-head seeds on each.

### What a trade costs

A trade goes in 10 s after its window starts and out at the window's end, hedged with VTI, and pays a share of the
quoted half-spread on the way in and on the way out. That share is **measured**: each stock-day's effective over
quoted spread (EFQ) from WRDS Intraday Indicators (`pull_wrds_spreads.py`, `efq_table.py`).

| option | cost charged |
|---|---|
| none (the default) | the table's share for that stock-day (`paths.EFQ`, or `$CFWM_EFQ`); result names end in `_dyn` |
| `--efq-by DIR` | the same from another copy of the table |
| `--efq X --efq-by DIR` | X times the measured share |
| `--efq-by none [--efq X]` | a flat X of the quoted spread (0.5 unless named) |
| `--efq X` alone | refused: say which of the two it is |

In training the cost rises from zero to the full charge over the first 10% of the policy head's steps (`--ramp 0.1`)
and the first 50% of the supervised run's (`--ramp 0.5`).

### Grading

The trained sizes on the test year's set 1 (one shift a test day, the same for every arm). Reported together: the
Sharpe ratio of the 15-minute windows' summed profits after costs, x sqrt(252 x windows a day) (`sharpe_win`), and
the share of decisions (a stock in a 15-minute window) that hold a position (`traded`).

**The minimum position** (`scripts/v2/min_position.py`). Every model sizes every decision, so the ones it does not
mean to trade still carry a tiny size that pays the spread. A size under the model's own root-mean-square size on
its training years (from the trainer's in-sample grade; known before the test year) is no trade: it is set to 0
before the Sharpe ratio is graded, and % traded counts what is left. The rule was chosen on the validation year
(2014) and is applied unchanged to every test year, on all stock-days and on the liquid sample, to a fold's models
on other years, and in the financial report. The trainers' own result files hold the grades without the rule (their
`eff` is a participation ratio, (sum |w|)^2 / (N sum w^2)); the grades under the rule are written beside them, same
names:

| tree under `DATA/v2` | sample | sizes |
|---|---|---|
| `sharpe_decoder`, `sharpe_transformer` | all stock-days | every size (the trainers' files) |
| `liquid/...` | the liquid sample | every size |
| `minpos/...` | all stock-days | positions alone: what the figures read |
| `minpos/liquid/...` | the liquid sample | positions alone: what the main text's figures read |

The liquid sample: a stock-day is in it when, over the 20 market days before it, the stock traded at least $10M a
day and in at least 20% of the session's minutes, and its market value at the previous close was at least $1B
(`scripts/financial/liquidity.py`). The models are the same ones, trained on all stock-days; a size outside the
sample is dropped.

```bash
uv run scripts/v2/dump_positions.py --year 2014            # every decision of the test year and each head's size on it
uv run scripts/v2/dump_positions.py --year 2014 --sup      # the supervised runs' sizes added
uv run scripts/v2/liquid_grades.py --years 2014            # the three trees above, from the saved sizes
uv run scripts/v2/grade_other_years.py --fold 2014 --what later     # a fold's models on later years (fig_staleness)
uv run scripts/v2/grade_other_years.py --fold 2014 --what train     # ... and on its training years
```

`dump_positions.py` grades every head again and stops unless the Sharpe ratio is the trainer's own. Both need a
fold's three first-stage seeds. `CFWM_MINPOS=0` draws a figure from the grades without the rule;
`CFWM_SAMPLE=liquid` draws the liquid version (`<name>_liquid`).

### The sweeps

The compute figure, the batch-size figure, the context-length figure and the table of the policy head on the
encoder's embeddings read more runs of the same programs, told apart by name alone; the docstrings of
`plot_flops_shift.py`, `plot_ablations.py`, `plot_context.py` and `grade_hist.py` list the names they look for.

| sweep | runs |
|---|---|
| training compute, World Model | the predictor at 2.5 / 5 / 10 passes (`_sh2p5`, `_sh5n5`, `_sh10n10`) with heads of 500 / 1,000 / 2,000 steps |
| training compute, Frozen Return | the return model at 10 / 19 / 38 passes over as many sets (`_supt_sh10n10`, `_supt_sh19n19`, `_supt_sh38n38`) |
| training compute, Supervised (Sharpe) | 340 / 680 / 1,360 / 2,960 steps on 5 / 9 / 18 / 38 sets |
| days in a step | the policy heads at 4 ... 256 days a step with days x steps = 256,000 (names `_d<days>..._abl`); the supervised run with days x steps = 47,360 |
| earlier days of context | every method with `--days-back 0`, `1` and `5` in every stage (names `_day_b0t`, `_day_b1t`, `_day_b5t`; the reported models read 2), first-stage seed 0 |
| policy head without the dynamics model | `train_sharpe_transformer.py --backbone last`, `mean`, `pool`, `same` and `recent --hist-last 4`: the policy head on the encoder's embeddings, 2,000 steps of 128 days, on ten and on 38 sets (names `_hist_<kind>_p<sets>_d128_s2000_dyn`) |

```bash
# the policy head on the latest embedding and the mean of the earlier ones, ten sets (sets 4-10 read once each)
uv run scripts/v2/train_sharpe_transformer.py --enc ${E}__shift1 --out ${B}_hist_mean_p10_d128_s2000_dyn \
    --train $TR --test $TE --backbone mean --days 128 --steps 2000 --ramp 0.1 --every 125 \
    --copies shift2 shift3 --pool $(printf 'shift%d ' $(seq 4 10)) --pool-once
```

`liquid_sweeps.py --what batch | compute | context` grades the sweeps' models on both samples under the minimum
position; `grade_hist.py` does the same for the policy heads on the embeddings. The mini-batch figure's
populations are the reported heads trained once more with `--save-windows`, and the supervised runs' own
`windows.npz` (`run_fold.sh` passes `--save-windows shift2 shift3 shift4`); `scripts/draw_figures.sh` names the
files. The gradient signal-to-noise measurements: `gradient_snr_selftest.py init FOLD SEED` builds a fold's
untrained models, `gradient_snr_probe.py` measures, `gradient_snr_analyze.py` tabulates.

## Figures

```bash
scripts/draw_figures.sh                  # plots/paper/*.pdf, *.png and the numbers drawn, plots/v2/*.csv
REPORT=1 scripts/draw_figures.sh         # also the portfolio report and the paper's exhibits from it (needs pdflatex)
```

| figure | script |
|---|---|
| `fig_architecture_big` | `scripts/paper/fig_architecture.py` |
| `fig_compute` | `plot_flops_shift.py` |
| `fig_years_test`, `fig_years_in_sample` | `plot_shift_years.py` |
| `fig_ablation_batch` | `plot_ablations.py --what batch` |
| `fig_minibatch_sharpe` | `plot_minibatch_sharpe.py` |
| `fig_gradient_snr` | `plot_gradient_snr_paper.py`; the paper's Table 1: `gradient_snr_criterion.py` |
| `fig_staleness` | `plot_staleness.py` |
| `fig_efq_by_year`, `fig_efq_by_month` | `plot_efq_dist.py`; the spread tables: `spread_trends.py` |
| `fig_growth` and the portfolio tables | `scripts/financial/paper_exhibits.py` |
| the table of the head on both models' features | `concat_table.py [--latex]` |
| `fig_context` | `plot_context.py` |
| the table of the policy head on the encoder's embeddings | `hist_table.py` |

A figure draws what is there: a year, a seed or a setting that has not been run is left out, and the script says so.

## What is and is not here

This is the code the paper's results were produced with, cut down to what the reported pipeline uses. The programs
keep options beyond the reported configuration (other encoders' pairings, other positions, other losses); those
paths were not run for the paper, are not tested here, and a few need inputs that no program of this repository
builds. `scripts/run_fold.sh` is the path that was run.

## Citation

```bibtex
@misc{merchant2026learningtradeefficientlyfinancial,
      title={Learning to Trade Efficiently with Financial World Models},
      author={Humzah Merchant and Bradford Levy and Randall Balestriero},
      year={2026},
      eprint={2612.41421},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.41421},
}
```
