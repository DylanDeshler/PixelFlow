#!/bin/bash
# Muon width-rule validation (user, 2026-12-17). Until now the Muon matrices transferred with AdamW's muP rule (lr x 192 / width), which
# for match_rms Muon's full-rank updates shrinks the hidden weights by ~1/sqrt(2) per width doubling (weight_norms.py: qkv RMS x
# sqrt(fan_in) 2.35 / 1.59 / 1.08 at W192 / S / B; B's weights at their weight-decay equilibrium from epoch ~50, where its decayed FID
# stopped improving). Now train_*.py --mup_muon=spectral (default): lr x sqrt(192 / width), wd x sqrt(width / 192). W192 is unchanged.
# Tune small: pixel S, then latent S-width, each as a tuning candidate (predict-and-stop, >= 20 epochs) with the old run's exact
# settings otherwise, compared with the old run at the same epochs (guided FID-2K, its prediction) and on weight sizes vs W192.
# Resumable; box 1's keepalive runs it (FIN=muon_val.finished).
set -u
DATA=${JIT_DATA_ROOT:-/data}/in1k_128
STUDY=runs/study
Q=runs/queue_logs
GPU_LOCK=$Q/gpu.lock
mkdir -p "$Q"
EVAL="--phema_stds=0.02,0.05,0.10 --phema_dtype=bfloat16 --phema_every_epochs=5 --fid_num_images=10000 --guided_eval=True --converge_tol=0.02 --converge_patience=2 --warmup_updates=500"
PIX_BASE="config/jit_in1k_128.py --optimizer_type=muon --data_dir=$DATA $EVAL --diag=False --trend_plots=False --progress_gif=False --mup_base_width=192"
LAT_BASE="--data_dir=$DATA --recipe=sit --optimizer_type=muon --patch_size=2 $EVAL --mup_base_width=192 --fid_num_images=2000 --probe_blocks="
SETTLE="--settle_tol=0.02 --settle_patience=2 --settle_min_epochs=20 --settle_max_epochs=50"
rdir() { echo "$STUDY/runs/$1"; }
step() { # name command...: skipped if done
    local name=$1; shift
    [ -e "$Q/$name.done" ] && { echo "skip $name (done)"; return 0; }
    echo "=== $(date '+%F %T') start $name : $*"
    flock "$GPU_LOCK" "$@" 2>&1 | tee "$Q/$name.log"; local rc=${PIPESTATUS[0]}
    echo "=== $(date '+%F %T') end $name (exit $rc)"
    [ "$rc" -eq 0 ] && touch "$Q/$name.done"; return "$rc"
}
compare() { # old-id new-id: guided FID-2K at matched epochs and the predicted epoch-100 value
    python - "$(rdir $1)" "$(rdir $2)" <<'PY'
import sys, predict_fid
a, b = (predict_fid.history(r, 'val/guided_fid') for r in sys.argv[1:3])
da = dict((round(e), f) for e, f in a)
print(f'>>> guided FID-2K, old rule -> spectral ({sys.argv[1].split("/")[-1]} -> {sys.argv[2].split("/")[-1]}):')
for e, f in b:
    print(f'    epoch {e:5.1f}: {da.get(round(e), float("nan")):6.2f} -> {f:6.2f}')
for name, h in (('old', [x for x in a if x[0] <= b[-1][0] + 0.5]), ('spectral', b)):
    p = predict_fid.predict(h, 100.0, predict_fid.floor_of(sys.argv[2]))
    print(f'    {name}: predicted epoch-100 guided FID-2K from epochs <= {h[-1][0]:.0f}: {p:.2f}' if p else f'    {name}: no prediction')
PY
}
last_kept() { ls "$1"/ckpt_*.pt | sed 's/.*ckpt_\([0-9]*\)\.pt/\1/' | sort -n | tail -1; }

# first: the rest of study.sh's pixel B guidance diagnostic (same step names; finished ones skip), widened to CFG 8 at t >= 0.25 and 11 at
# t >= 0.4 (the 0.25 optimum sat at its top scale): decayed epoch-65 vs epoch-110 model, FID-10K, EMA 0.02
for m_ in br_b_pixel_e55:81315 br_b_pixel_e100:137610; do
    r_=${m_%%:*}; i_=${m_##*:}
    for v_ in 0.1:2.0,2.5 0.25:3.0,4.0,5.5 0.4:4.0,6.0,8.0 0.25:8.0:w 0.4:11.0:w; do
        lo_=$(echo $v_ | cut -d: -f1); cf_=$(echo $v_ | cut -d: -f2); w_=$(echo $v_ | cut -d: -f3)
        step "gdiag_${r_}_lo$lo_${w_:+_w}" python eval_jit.py --ckpt="$(rdir $r_)/ckpt_$i_.pt" --data_dir=$DATA --phema_std=0.02 --sweep_num_images=10000 \
            --final_num_images=10000 --out_dir="$(rdir $r_)/eval_gdiag_lo$lo_${w_:+_w}" --interval_min=$lo_ --interval_max=1.0 --cfgs=$cf_ --seed=1 --plot=False || true
    done
done

# pixel S (tune_pixS_bn128's settings)
step mupfix_pixS python train_jit.py $PIX_BASE $(cat "$STUDY/args/tune_pixS_bn128.txt") --mup_muon=spectral --epochs=100 --eval_every_epochs=5 $SETTLE \
    --out_dir="$(rdir mupfix_pixS)" || exit 1
compare tune_pixS_bn128 mupfix_pixS | tee "$STUDY/decisions/mupfix_pixS.txt"
it=$(last_kept "$(rdir mupfix_pixS)")
python weight_norms.py "$(rdir tune_pix_wd4)/ckpt_81315.pt" "$(rdir tune_pixS_bn128)/ckpt_$it.pt" "$(rdir mupfix_pixS)/ckpt_$it.pt" \
    | tee -a "$STUDY/decisions/mupfix_pixS.txt"

# pixel B under the spectral rule, conditioned two ways: does its decayed FID keep improving past epoch 55, and is the KV-prefix class
# table (chosen at W192, D1) the problem at B? (user, 2026-12-17: in-context vs KV prefix at scale is the prime suspect). Old rule, KV
# prefix: decayed 11.51 / 10.77 / 10.11 at epochs 35 / 50 / 65, then 10.20 at 110. Each arm: the constant run to epoch 65 (b_pixel's
# settings otherwise), decay branches from 25, 40, 55 (10 epochs, linear to 0, from post-hoc EMA 0.02, fresh optimizer), FID-10K of
# each branch end and of the constant run at the same step (CFG 3 / 4 / 6, EMA 0.02)
pixB_test() { # id conditioning-flags [last-epoch (65)] [branch epochs ("25 40 55")]
    local id=$1 cond=$2 last=${3:-65} brs=${4:-25 40 55} e it end br bd start
    local base; base=$(sed -e 's/--kv_prefix_len=[^ ]*//' -e 's/--kv_prefix_class_tokens=[^ ]*//' "$STUDY/args/b_pixel.txt")
    echo "$base $cond --mup_muon=spectral" > "$STUDY/args/$id.txt"
    local res=""; [ -e "$(rdir $id)/ckpt.pt" ] && res="--init_from=resume" # (a restarted queue continues the run)
    step $id python train_jit.py $PIX_BASE $(cat "$STUDY/args/$id.txt") --max_updates=$(( last * 1251 )) --out_dir="$(rdir $id)" $res || return 1
    for e in $brs; do
        it=$(( e * 1251 )); end=$(( it + 12510 )); br=br_${id}_e$e; bd=$(rdir $br)
        start="--branch_src=$(rdir $id) --branch_step=$it --branch_std=0.02"; [ -e "$bd/ckpt.pt" ] && start="--init_from=resume"
        step $br python train_jit.py $PIX_BASE $(cat "$STUDY/args/$id.txt") --epochs=$(( e + 10 )) --eval_every_epochs=10 --converge_tol=0 \
            --cooldown_from=$it --cooldown_updates=12510 --out_dir="$bd" $start || return 1
        step ${br}_dec10k python eval_jit.py --ckpt="$bd/ckpt_$end.pt" --data_dir=$DATA --phema_std=0.02 --sweep_num_images=10000 \
            --final_num_images=10000 --out_dir="$bd/eval_dec10k_s0.02" --interval_min=0.1 --interval_max=1.0 --cfgs=3.0,4.0,6.0 --seed=1 --plot=False || return 1
        step ${br}_const10k python eval_jit.py --ckpt="$(rdir $id)/ckpt_$end.pt" --data_dir=$DATA --phema_std=0.02 --sweep_num_images=10000 \
            --final_num_images=10000 --out_dir="$(rdir $id)/eval_const10k_e$(( e + 10 ))_s0.02" --interval_min=0.1 --interval_max=1.0 --cfgs=3.0,4.0,6.0 --seed=1 --plot=False || return 1
    done
}
pixB_report() {
    python - "$STUDY" "$@" <<'PY' | tee "$STUDY/decisions/mupfix_pixB.txt"
import sys, glob, json, os
st, ids = sys.argv[1], sys.argv[2:]
def best(d):
    fs = sorted(glob.glob(f'{st}/runs/{d}/eval_*.json'))
    return min(json.load(open(fs[-1]))['fid'].values()) if fs else float('nan')
old = {35: (12.69, 11.51), 50: (12.90, 10.77), 65: (12.23, 10.11)} # old rule, KV prefix (65: constant projected from epoch 55)
print('>>> pixel B, FID-10K at EMA 0.02, constant -> decayed: old rule KV prefix | ' + ' | '.join(ids))
for e in (25, 40, 55):
    print(f'    epoch {e + 10}: {old[e + 10][0]:.2f} -> {old[e + 10][1]:.2f} | ' + ' | '.join(
        f"{best(f'{i}/eval_const10k_e{e + 10}_s0.02'):.2f} -> {best(f'br_{i}_e{e}/eval_dec10k_s0.02'):.2f}" for i in ids))
PY
}
# timestep-MLP collapse at B (tmlp_probe.py, 2026-12-17): dead first-layer units 8 / 18 / 52 / 74 / 82% at epochs 20 / 35 / 50 / 65 / 100
# (S: 8 / 8 / 9 / 9 / 18%), AdamW sqrt(v) < eps on 72% of mlp.0. With t in [0, 1] every sinusoid phase is <= 1 rad (most cos features ~1
# at all t). Timestep experiments first (user, 2026-12-17; the in-context arm only if needed: RUN_IC=1): t x 1000 into the embedder (DiT's
# convention), then the same run with t in [0, 1] as the control; KV prefix + spectral rule, each to epoch 35 with the epoch-25 decay branch.
# Each eval logs train_jit.py's timestep stats (tmlp/*: pre-activation quantiles, dead units, t_emb variance over t, t vs class variance, adaLN
# t / class variance) and val/guided_cfg; train_log.jsonl the update ratios of t_embedder.mlp0 / mlp2 every 100 steps
KV="--kv_prefix_len=32 --kv_prefix_class_tokens=True"
pixB_test mupfix_pixB_t1000 "$KV --t_scale=1000" 35 25 || exit 1
pixB_test mupfix_pixB "$KV" 35 25 || exit 1
pixB_report mupfix_pixB_t1000 mupfix_pixB
python tmlp_probe.py "$(rdir mupfix_pixB_t1000)"/ckpt_{25020,43785}.pt "$(rdir mupfix_pixB)"/ckpt_{25020,43785}.pt "$(rdir b_pixel)"/ckpt_{25020,43785}.pt 2>&1 \
    | tee "$STUDY/decisions/mupfix_pixB_t1000.txt"
# then single-change ablations of the control (each to epoch 35 with the epoch-25 decay branch), after the label probe (decisions/
# cfg_label_probe.csv: class contrasts keep growing at B, guidance efficiency falls at high noise) and the second review (2026-12-18):
# 1. in-context class tokens instead of the static KV-prefix table (they attend both ways and evolve through the blocks; JiT's default)
# 2. no weight decay (decay timescale 1 / (lr wd) = 25 epochs at every width, overlapping the plateau; official JiT and our latents use 0)
# 3. adaLN modulation projections on AdamW instead of Muon (official JiT: AdamW throughout)
pixB_test mupfix_pixB_ic "--in_context_len=32 --batch_size=512 --gradient_accumulation_steps=2" 35 25 || exit 1 # (32 extra tokens from block 4: 2 x 512 for memory)
pixB_test mupfix_pixB_wd0 "$KV --weight_decay=0" 35 25 || exit 1
pixB_test mupfix_pixB_adaln_adamw "$KV --muon_adaln=False" 35 25 || exit 1
# 4. bottleneck 256 instead of 128 (second review, 2026-12-21): each 768-value patch enters through a rank-128 linear map at every
#    width, so a wider trunk can't recover what the input layer discards; 128 was chosen at S by a 0.3% projected margin.
#    The bottleneck -> width projection keeps the muP bottleneck rule (base 128: lr x 0.5 at 256)
pixB_test mupfix_pixB_bn256 "$KV --bottleneck_dim=256" 35 25 || exit 1
# 5. the second review's guidance-interval audit on existing checkpoints (queues/pixel_plateau_audit.sh): decayed epoch-65 vs
#    epoch-110 B, lower cutoff 0.1 / 0.25 x upper cutoff 1.0 / 0.85, CFG grids, FID-10K, EMA 0.02, seed 3 (46 evals, ~4 h)
step pixel_plateau_audit bash queues/pixel_plateau_audit.sh || true
pixB_report mupfix_pixB mupfix_pixB_t1000 mupfix_pixB_ic mupfix_pixB_wd0 mupfix_pixB_adaln_adamw mupfix_pixB_bn256
python tmlp_probe.py "$(rdir mupfix_pixB_ic)"/ckpt_43785.pt "$(rdir mupfix_pixB_wd0)"/ckpt_43785.pt "$(rdir mupfix_pixB_adaln_adamw)"/ckpt_43785.pt 2>&1 \
    | tee -a "$STUDY/decisions/mupfix_pixB_t1000.txt"

if [ "${RUN_LATS:-1}" = 1 ]; then # (2026-12-22: deferred until after the JiT regression pair, queues/chain_jit_regression.sh)
# latent S-width on DiTo-S (m_S_w384_frac1's settings)
step mupfix_latS python train_latent.py $LAT_BASE $(cat "$STUDY/args/m_S_w384_frac1.txt") --mup_muon=spectral --epochs=100 --eval_every_epochs=5 $SETTLE \
    --out_dir="$(rdir mupfix_latS)" || exit 1
compare m_S_w384_frac1 mupfix_latS | tee "$STUDY/decisions/mupfix_latS.txt"
it=$(last_kept "$(rdir mupfix_latS)")
python weight_norms.py "$(rdir tune_lat_lr0.00113)/ckpt_$it.pt" "$(rdir m_S_w384_frac1)/ckpt_$it.pt" "$(rdir mupfix_latS)/ckpt_$it.pt" 2>&1 \
    | tee -a "$STUDY/decisions/mupfix_latS.txt"
echo "validation done: see $STUDY/decisions/mupfix_*.txt" > "$Q/muon_val.finished"
fi
