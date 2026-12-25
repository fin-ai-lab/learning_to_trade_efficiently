#!/usr/bin/env bash
# One walk-forward fold of the paper, every option of the reported configuration spelled out: the encoder, the 38
# shifted sets of its latents, then the three arms (and the policy head on both models' features), each trained on
# the five calendar years T0..T1 and graded on the year after.
#
#   scripts/run_fold.sh T0 T1 [SEED]
#   scripts/run_fold.sh 2009 2013                      # the validation fold, graded on 2014
#   STAGES="wm frozen both" scripts/run_fold.sh 2019 2023 1
#   DRY=1 scripts/run_fold.sh 2009 2013                # print the commands, run nothing
#
# STAGES (default: all, in this order)
#   encoder  the encoder of one 15-minute view, 250,000 steps                  (once a fold: skipped when it is there)
#   sets     38 shifted sets of the training years, set 1 of the test year     (once a fold: skipped when set 38 is there)
#   wm       World Model: the predictor (10 passes over sets 1-10), the return ridge on its forecast, its forecast
#            of every window of the ten sets and of the test year, three policy heads
#   frozen   Frozen Return: the return model (38 passes over the 38 sets), the first 64 principal coordinates of its
#            hidden state in float32 on the same windows, three policy heads
#   both     the two models' features side by side under one policy head (needs wm and frozen of the same SEED)
#   sup      Supervised (Sharpe): the same transformer sizing the trades itself, 2,960 steps of 16 days
#
# SEED (default 0) is the first stage's seed; the paper has seeds 0, 1 and 2 in every fold, on the fold's one encoder
# and sets. Each policy-head run trains three heads (--seeds 3).
#
# Needs the data of the README's "Data" section: the day store, the market ETF's series, the cost table.
# Memory: the reported runs had one GPU of 80 GB or more each; the supervised run holds three sets on the GPU (about
# 73 GiB), a policy-head run six (--pool-at-once 2: sets 1-4 and two more at a time).
set -euo pipefail
cd "$(dirname "$0")/.."

[ $# -ge 2 ] || { sed -n '2,10p' "$0"; exit 1; }
T0="$1"; T1="$2"; SEED="${3:-0}"
TEST=$((T1 + 1)); NY=$((T1 - T0 + 1))
STAGES="${STAGES:-encoder sets wm frozen both sup}"
PY="${PY:-uv run python}"
DATA="${CFWM_DATA:-data}"

ENC="lejepa15_warp_${T0:2:2}${T1:2:2}_p16l8w144_s250k"                 # the encoder; its set i is ${ENC}__shift<i>
BASE="wml_l15warp${T0:2:2}${T1:2:2}_p16l8w144_s250k_day_b2t"
sfx=""; ssfx=""
[ "${SEED}" = 0 ] || { sfx="_seed${SEED}"; ssfx="_s${SEED}"; }
WM="${BASE}_sh10n10${sfx}"                                             # the predictor
FR="${BASE}_supt_sh38n38${sfx}"                                        # the return model
CAT="${BASE}_catf_sh10n10_supt_sh38n38${sfx}"                          # the two side by side
SUP="${BASE}_fl_scratchshr10_p38_d16_lr2p5e-4_s2960_dyn_r50${ssfx}"    # the supervised run
HEAD="wf${NY}_efq1_ridge_ramp0.1_s2000_sharpe_b1"                      # the policy heads' result names start so
TR="${T0}-01-01 ${T1}-12-31"; TE="${TEST}-01-01 ${TEST}-12-31"
COPIES="shift2 shift3 shift4"                                          # the sets a run holds beside set 1
POOL10="shift5 shift6 shift7 shift8 shift9 shift10"                    # the further sets its steps go over
POOL38="$(seq -f 'shift%g' -s ' ' 5 38)"

run() {
    echo "+ $*"
    [ -n "${DRY:-}" ] || "$@"
}
has() { case " ${STAGES} " in *" $1 "*) return 0 ;; esac; return 1; }

features() {  # <run> [the ridge's feature options]: the ridge, then what the policy head reads of every window
    local r="$1"; shift
    run ${PY} scripts/v2/ridge_wm_latent.py --run "${r}" "$@" --copies ${COPIES}                 # the fit
    run ${PY} scripts/v2/ridge_wm_latent.py --run "${r}" "$@" --eval ${TR} --dump                # set 1
    for s in ${COPIES} ${POOL10}; do                                                             # sets 2-10
        run ${PY} scripts/v2/ridge_wm_latent.py --run "${r}" "$@" --eval ${TR} --dump --no-ic --cache "${s}"
    done
    run ${PY} scripts/v2/ridge_wm_latent.py --run "${r}" "$@" --eval ${TE} --dump                # the test year
}

policy_head() {  # <run> <ridge> <name>: three heads on the ten sets, graded on the test year
    # The cost is the default: each stock-day's measured share of the quoted spread (the table at paths.EFQ),
    # ramped in over the first 10% of the steps.
    run ${PY} scripts/v2/train_sharpe_decoder.py --run "$1" --ridge "$2" --test-years "${TEST}" --train-years "${NY}" \
        --steps 2000 --every 125 --loss sharpe --seeds 3 --bucket 1 --ramp 0.1 --days 128 --lr 1e-3 --hidden 256 \
        --name "$3" --copies ${COPIES} --pool ${POOL10} --pool-at-once 2 --pool-check --save-models
}

if has encoder; then
    if [ -f "${DATA}/v2/lejepa15/${ENC}/last.pt" ]; then
        echo "encoder ${ENC}: there"
    else
        run ${PY} scripts/v2/train_lejepa15.py --out "${ENC}" --steps 250000 --batch 512 --pairs warp \
            --warp-knots 8 --warp-strength 0.75 --lr 5e-4 --wd 0.05 --warmup 2000 --patch 16 --layers 8 --width 144 \
            --train-dates ${TR} --val-dates ${TE} --build gpu
    fi
fi

if has sets; then
    # In set i every day's 15-minute windows start 1-899 s after the grid's (a draw a day and a set).
    if [ -d "${DATA}/v2/view_latents/${ENC}__shift38" ]; then
        echo "sets of ${ENC}: there"
    else
        run ${PY} scripts/v2/build_view_latents.py --enc "${ENC}" --aug shift --build gpu --copies $(seq 1 38) \
            --start "${T0}-01-01" --end "${T1}-12-31"
        run ${PY} scripts/v2/build_view_latents.py --enc "${ENC}" --aug shift --build gpu --copies 1 \
            --start "${TEST}-01-01" --end "${TEST}-12-31"
    fi
fi

if has wm; then
    run ${PY} scripts/v2/train_wm_latent.py --enc "${ENC}__shift1" --out "${WM}" --ctx day --no-stats --batch 1024 \
        --epochs 10 --lr 5e-4 --wd 0.05 --warmup 2000 --pred-layers 6 --pred-width 384 --dims 64 --pos learned \
        --eval-every 10000 --days-back 2 --day-token --start-date "${T0}-01-01" \
        --split-dates "${T1}-12-31" "${TEST}-12-31" --seed "${SEED}" --copies ${COPIES} --pool ${POOL10}
    features "${WM}"
    policy_head "${WM}" ridge_last "${HEAD}_p10_dyn"
fi

if has frozen; then
    run ${PY} scripts/v2/train_wm_latent.py --enc "${ENC}__shift1" --out "${FR}" --ctx day --sup --label traded \
        --cell-size 128 --no-stats --batch 1024 --epochs 38 --lr 5e-4 --wd 0.05 --warmup 2000 --pred-layers 6 \
        --pred-width 384 --dims 64 --pos learned --eval-every 10000 --days-back 2 --day-token \
        --start-date "${T0}-01-01" --split-dates "${T1}-12-31" "${TEST}-12-31" --seed "${SEED}" \
        --copies ${COPIES} --pool ${POOL38}
    features "${FR}" --feats hidpc --pcs 64 --precision full
    policy_head "${FR}" ridge_last_hidpc64f "${HEAD}_hidpc64f_p10_dyn"
fi

if has both; then
    # (--remove-sources would delete each pair of feature files as the joined one is written)
    run ${PY} scripts/v2/concat_features.py --a "${WM}" --a-ridge ridge_last --b "${FR}" --b-ridge ridge_last_hidpc64f \
        --out "${CAT}" --ridge ridge_cat
    policy_head "${CAT}" ridge_cat "${HEAD}_cat_p10_dyn"
fi

if has sup; then
    # The cost as above, ramped in over the first 50% of the steps. No run reads a set twice: 2,960 steps of 16
    # days are 38 passes over the training years, a set a pass. --save-windows: the finished model's profit in every
    # window of four sets of the training years (<run>/windows.npz), what the mini-batch figure draws from.
    run ${PY} scripts/v2/train_sharpe_transformer.py --enc "${ENC}__shift1" --out "${SUP}" --train ${TR} --test ${TE} \
        --days 16 --steps 2960 --every 250 --lr 2.5e-4 --head-lr 1e-3 --wd 0.05 --warmup 2000 --ramp 0.5 \
        --days-back 2 --pred-layers 6 --pred-width 384 --dims 64 --hidden 256 --bucket 1 \
        --copies shift2 shift3 --pool $(seq -f 'shift%g' -s ' ' 4 38) --seed "${SEED}" \
        --save-windows shift2 shift3 shift4
fi
