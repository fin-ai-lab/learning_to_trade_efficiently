#!/usr/bin/env bash
# Every figure and table of the paper, drawn from the result files under DATA (the runs of scripts/run_fold.sh and
# of the sweeps, graded: README, "Grading"). A figure draws what is there: a year, a seed or a setting that has not
# been run is left out and said so.
#
#   scripts/draw_figures.sh              # the figures: plots/paper/*.pdf, *.png; the numbers drawn: plots/v2/*.csv
#   REPORT=1 scripts/draw_figures.sh     # also the portfolio report and the exhibits taken from it (needs pdflatex)
set -uo pipefail
cd "$(dirname "$0")/.."
export NUMPY_MADVISE_HUGEPAGE=0 PYTHONPATH=plots
PY="${PY:-uv run python}"
DATA="${CFWM_DATA:-data}"
mkdir -p plots/paper plots/v2
failed=0
run() { echo "=== $*"; "$@" || { echo "FAILED: $*" >&2; failed=$((failed + 1)); }; }
liquid() { CFWM_SAMPLE=liquid run "$@"; }        # the liquid sample: the main text's figures (names ..._liquid)
stored() { CFWM_MINPOS=0 run "$@"; }             # the grades of every size as stored, without the minimum position

run ${PY} scripts/paper/fig_architecture.py                               # fig_architecture (synthetic data)

run ${PY} scripts/v2/plot_shift_years.py                                  # fig_years_test: the arms, year by year
liquid ${PY} scripts/v2/plot_shift_years.py
stored ${PY} scripts/v2/plot_shift_years.py --in-sample                   # fig_years_in_sample: on the training years

run ${PY} scripts/v2/plot_flops_shift.py                                  # fig_compute: Sharpe against training FLOPs
liquid ${PY} scripts/v2/plot_flops_shift.py

FROZEN="--frozen supt_sh38n38 --frozen-ridge ridge_last_hidpc64f"         # fig_ablation_batch: days in a step
run ${PY} scripts/v2/plot_ablations.py --what batch ${FROZEN}
liquid ${PY} scripts/v2/plot_ablations.py --what batch ${FROZEN}

run ${PY} scripts/v2/plot_staleness.py                                    # fig_staleness: a fold's models in later years
liquid ${PY} scripts/v2/plot_staleness.py

run ${PY} scripts/v2/concat_table.py                                      # the table of the head on both models' features
liquid ${PY} scripts/v2/concat_table.py

run ${PY} scripts/v2/plot_context.py                                      # fig_context: earlier days of context read
liquid ${PY} scripts/v2/plot_context.py

run ${PY} scripts/v2/hist_table.py                                        # the table of the policy head on the embeddings

run ${PY} scripts/v2/gradient_snr_analyze.py --folds $(seq 2014 2024)     # the probes' tables
run ${PY} scripts/v2/plot_gradient_snr_paper.py                           # fig_gradient_snr, plots/v2/gradient_snr.csv
run ${PY} scripts/v2/gradient_snr_measurements.py                         # the compute criterion's measurements
run ${PY} scripts/v2/gradient_snr_criterion.py                            # the criterion, fold by fold

run ${PY} scripts/v2/plot_efq_dist.py                                     # fig_efq_by_year, fig_efq_by_month: the cost table
liquid ${PY} scripts/v2/plot_efq_dist.py
run ${PY} scripts/v2/spread_trends.py                                     # quoted and effective spreads, year by year

# fig_minibatch_sharpe: the Sharpe ratio of a mini-batch against its population's. The populations are every
# 15-minute window of a fold's training years under one model's sizes -- files written by --save-windows: the policy
# heads trained once more under the names ..._p10_dyn_win and (128 days a step, the batch-size sweep's)
# ..._p10_dyn_abl, the Frozen Return's on the full-precision features (ridge_last_hidpc64f), and the three supervised
# runs with --save-windows shift2 shift3 shift4. {tag}: a fold's training years (0913 ... 1923).
B='wml_l15warp{tag}_p16l8w144_s250k_day_b2t'
H="${DATA}/v2/sharpe_decoder/${B}"
W="${H}_sh10n10_wf5_efq1_ridge_ramp0.1_s2000_sharpe_b1"
F="${H}_supt_sh38n38_wf5_efq1_ridge_ramp0.1_s2000_sharpe_b1"
T="${DATA}/v2/sharpe_transformer/${B}_fl_scratchshr10_p38_d16_lr2p5e-4_s2960_dyn_r50"
run ${PY} scripts/v2/plot_minibatch_sharpe.py --arms \
    "wm=${W}_p10_dyn_win_windows.npz,${W}_p10_dyn_abl_windows.npz" \
    "frozen=${F}_hidpc64f_p10_dyn_win_windows.npz,${F}_hidpc64f_p10_dyn_abl_windows.npz" \
    "sup=${T}/windows.npz,${T}_s1/windows.npz,${T}_s2/windows.npz" \
    --year $(seq 2015 2024) --who start0 start s0 --level --out plots/paper/fig_minibatch_sharpe

if [ -n "${REPORT:-}" ]; then
    run ${PY} scripts/financial/build_report.py                           # plots/financial/financial_analysis.pdf
    FIN_SUBSET=liquid run ${PY} scripts/financial/build_report.py         # ..._liquid.pdf
    run ${PY} scripts/financial/paper_exhibits.py                         # fig_growth and four tables
    FIN_SUBSET=liquid run ${PY} scripts/financial/paper_exhibits.py
fi
[ "${failed}" = 0 ] || { echo "${failed} command(s) failed" >&2; exit 1; }
