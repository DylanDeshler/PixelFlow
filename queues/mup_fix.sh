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

# latent S-width on DiTo-S (m_S_w384_frac1's settings)
step mupfix_latS python train_latent.py $LAT_BASE $(cat "$STUDY/args/m_S_w384_frac1.txt") --mup_muon=spectral --epochs=100 --eval_every_epochs=5 $SETTLE \
    --out_dir="$(rdir mupfix_latS)" || exit 1
compare m_S_w384_frac1 mupfix_latS | tee "$STUDY/decisions/mupfix_latS.txt"
it=$(last_kept "$(rdir mupfix_latS)")
python weight_norms.py "$(rdir tune_lat_lr0.00113)/ckpt_$it.pt" "$(rdir m_S_w384_frac1)/ckpt_$it.pt" "$(rdir mupfix_latS)/ckpt_$it.pt" 2>&1 \
    | tee -a "$STUDY/decisions/mupfix_latS.txt"
# pixel B under the spectral rule: does its decayed FID keep improving past epoch 55? (old rule: decayed 11.51 / 10.77 / 10.11 at
# epochs 35 / 50 / 65, then 10.20 at 110). The constant run to epoch 65 (b_pixel's settings), decay branches from 25, 40, 55 (10 epochs,
# linear to 0, from post-hoc EMA 0.02, fresh optimizer), FID-10K of each branch end and of the constant run at the same step
step mupfix_pixB python train_jit.py $PIX_BASE $(cat "$STUDY/args/b_pixel.txt") --mup_muon=spectral --max_updates=81315 \
    --out_dir="$(rdir mupfix_pixB)" || exit 1
echo "$(cat "$STUDY/args/b_pixel.txt") --mup_muon=spectral" > "$STUDY/args/mupfix_pixB.txt"
for e in 25 40 55; do
    it=$(( e * 1251 )); end=$(( it + 12510 )); br=br_mupfix_pixB_e$e; bd=$(rdir $br)
    start="--branch_src=$(rdir mupfix_pixB) --branch_step=$it --branch_std=0.02"; [ -e "$bd/ckpt.pt" ] && start="--init_from=resume"
    step $br python train_jit.py $PIX_BASE $(cat "$STUDY/args/mupfix_pixB.txt") --epochs=$(( e + 10 )) --eval_every_epochs=10 --converge_tol=0 \
        --cooldown_from=$it --cooldown_updates=12510 --out_dir="$bd" $start || exit 1
    step ${br}_dec10k python eval_jit.py --ckpt="$bd/ckpt_$end.pt" --data_dir=$DATA --phema_std=0.02 --sweep_num_images=10000 \
        --final_num_images=10000 --out_dir="$bd/eval_dec10k_s0.02" --interval_min=0.1 --interval_max=1.0 --cfgs=3.0,4.0,6.0 --seed=1 --plot=False || exit 1
    step ${br}_const10k python eval_jit.py --ckpt="$(rdir mupfix_pixB)/ckpt_$end.pt" --data_dir=$DATA --phema_std=0.02 --sweep_num_images=10000 \
        --final_num_images=10000 --out_dir="$(rdir mupfix_pixB)/eval_const10k_e$(( e + 10 ))_s0.02" --interval_min=0.1 --interval_max=1.0 --cfgs=3.0,4.0,6.0 --seed=1 --plot=False || exit 1
done
python - "$STUDY" <<'PY' | tee "$STUDY/decisions/mupfix_pixB.txt"
import sys, glob, json
st = sys.argv[1]
def best(d):
    fs = sorted(glob.glob(f'{st}/runs/{d}/eval_*.json'))
    return min(json.load(open(fs[-1]))['fid'].values()) if fs else float('nan')
old = {35: (12.69, 11.51), 50: (12.90, 10.77), 65: (12.23, 10.11)} # old rule (65: constant projected from epoch 55)
print('>>> pixel B, FID-10K at EMA 0.02: constant -> decayed, old rule | spectral rule')
for e in (25, 40, 55):
    c, d = best(f'mupfix_pixB/eval_const10k_e{e + 10}_s0.02'), best(f'br_mupfix_pixB_e{e}/eval_dec10k_s0.02')
    print(f'    epoch {e + 10}: {old[e + 10][0]:.2f} -> {old[e + 10][1]:.2f} | {c:.2f} -> {d:.2f}')
PY
python weight_norms.py "$(rdir b_pixel)/ckpt_81315.pt" "$(rdir mupfix_pixB)/ckpt_81315.pt" "$(rdir tune_pix_wd4)/ckpt_81315.pt" 2>&1 | tee -a "$STUDY/decisions/mupfix_pixB.txt"
echo "validation done: see $STUDY/decisions/mupfix_*.txt" > "$Q/muon_val.finished"
