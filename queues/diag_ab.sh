#!/bin/bash
# Why do pixel (JiT) runs plateau in guided FID and scale poorly with compute? Two checks before the study resumes (user, 2026-12-15):
#  A  evaluation protocol: pixel B (epoch 35) and pixel S (epoch 100), fresh 10K samples (seed 1): CFG 3/4/6/9 at post-hoc EMA 0.02,
#     then at the best of those EMA 0.01, the raw weights, and 100 Heun steps. (Same step names and folders as study.sh's diagnostics
#     block, so the study skips them afterwards.)
#  B  lr noise floor: branch both checkpoints into new run folders (cool_*; the originals are not touched) and resume with the lr
#     decaying linearly to 0 over 10 epochs (warmup-stable-decay cooldown), then the same 10K CFG sweep at the end.
# Resumable (done markers in runs/queue_logs). Run from the repo:  bash queues/diag_ab.sh 2>&1 | tee -a runs/queue_logs/diag_ab.log
set -u
DATA=${JIT_DATA_ROOT:-/data}/in1k_128
STUDY=runs/study
Q=runs/queue_logs
GPU_LOCK=$Q/gpu.lock
mkdir -p "$Q"
source queues/fast_data.sh # the image arrays on local NVMe (removed on exit; falls back to $DATA)
EVAL="--phema_stds=0.02,0.05,0.10 --phema_dtype=bfloat16 --phema_every_epochs=5 --fid_num_images=10000 --guided_eval=True --converge_tol=0.02 --converge_patience=2 --warmup_updates=500"
PIX_BASE="config/jit_in1k_128.py --optimizer_type=muon --data_dir=$DATA $EVAL --diag=False --trend_plots=False --progress_gif=False --mup_base_width=192"
GUIDE="--interval_min=0.1 --interval_max=1.0"
rdir() { echo "$STUDY/runs/$1"; }
step() { # name command...: skipped if done; output to its log and the screen
    local name=$1; shift
    [ -e "$Q/$name.done" ] && { echo "skip $name (done)"; return 0; }
    echo "=== $(date '+%F %T') start $name : $*"
    flock "$GPU_LOCK" "$@" 2>&1 | tee "$Q/$name.log"; local rc=${PIPESTATUS[0]}
    echo "=== $(date '+%F %T') end $name (exit $rc)"
    [ "$rc" -eq 0 ] && touch "$Q/$name.done"; return "$rc"
}
fids() { python -c "
import glob, json, sys
fs = glob.glob(sys.argv[1] + '/eval_*.json')
r = json.load(open(fs[0])) if fs else {'fid': {}}
f = {k: v['fid'] for k, v in (r.get('final') or {}).items() if isinstance(v, dict) and 'fid' in v} or r['fid']
print(' '.join(f'{k}:{float(v):.2f}' for k, v in sorted(f.items(), key=lambda t: float(t[0]))))" "$1"; }
best_cfg() { fids "$1" | tr ' ' '\n' | sort -t: -k2 -g | head -1 | cut -d: -f1; }
cfg_sweep() { # step id iter out [extra]: 10K at CFG 3/4/6/9, EMA 0.02
    step "$1" python eval_jit.py --ckpt="$(rdir $2)/ckpt_$3.pt" --data_dir=$DATA --phema_std=0.02 --sweep_num_images=10000 \
        --final_num_images=10000 --out_dir="$4" $GUIDE --cfgs=3.0,4.0,6.0,9.0 --seed=1 --plot=False ${5:-}
}

# ---- A: evaluation protocol ----------------------------------------------------------------------------------------------------------
diag_eval() { # id iter
    local id=$1 it=$2 dir; dir=$(rdir $1)
    cfg_sweep "diag_${id}_cfg" $id $it "$dir/eval_diag_cfg" || return 1
    local c; c=$(best_cfg "$dir/eval_diag_cfg")
    step "diag_${id}_ema0.01" python eval_jit.py --ckpt="$dir/ckpt_$it.pt" --data_dir=$DATA --phema_std=0.01 --sweep_num_images=10000 \
        --final_num_images=10000 --out_dir="$dir/eval_diag_ema0.01" $GUIDE --cfgs=$c --seed=1
    step "diag_${id}_raw" python eval_jit.py --ckpt="$dir/ckpt_$it.pt" --data_dir=$DATA --phema_std=0 --ema=0 --sweep_num_images=10000 \
        --final_num_images=10000 --out_dir="$dir/eval_diag_raw" $GUIDE --cfgs=$c --seed=1
    step "diag_${id}_steps100" python eval_jit.py --ckpt="$dir/ckpt_$it.pt" --data_dir=$DATA --phema_std=0.02 --sweep_num_images=10000 \
        --final_num_images=10000 --out_dir="$dir/eval_diag_steps100" $GUIDE --cfgs=$c --seed=1 --num_sampling_steps=100
}
diag_eval b_pixel 43785 || exit 1
diag_eval tune_pixS_bn128 125100 || exit 1

# ---- B: lr cooldown branches ---------------------------------------------------------------------------------------------------------
ck_iter() { python -c "import torch, sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['iter_num']))" "$1"; }
cooldown() { # source-id: branch the run's resume checkpoint (wherever it is, with its optimizer state) into cool_{id}_e{epoch}
             # and resume with the lr decaying linearly to 0 over 10 epochs; then the 10K CFG sweep at the end
    local src=$1 it; it=$(cat "$Q/cool_${src}.from" 2>/dev/null || ck_iter "$(rdir $src)/ckpt.pt") || return 1
    echo "$it" > "$Q/cool_${src}.from"
    local e0=$(( it / 1251 )) id="cool_${src}_e$(( it / 1251 ))" dir; dir=$(rdir "cool_${src}_e$(( it / 1251 ))")
    local ep=$(( e0 + 10 ))
    if [ ! -e "$dir/ckpt.pt" ]; then mkdir -p "$dir" && cp "$(rdir $src)/ckpt.pt" "$dir/ckpt.pt"; fi
    step "$id" python train_jit.py $PIX_BASE $(cat "$STUDY/args/$src.txt") --epochs=$ep --eval_every_epochs=5 --converge_tol=0 \
        --cooldown_from=$it --cooldown_updates=12510 --out_dir="$dir" --init_from=resume || return 1
    local end; end=$(( it + 12510 ))
    cfg_sweep "${id}_cfg" $id $end "$dir/eval_diag_cfg"
}
# raw (non-EMA) weights: only the resume checkpoints hold them; evaluated at that checkpoint's step against EMA 0.02 there
raw_eval() { # id
    local id=$1 it dir; dir=$(rdir $1); it=$(cat "$Q/cool_${id}.from" 2>/dev/null || ck_iter "$dir/ckpt.pt")
    step "diag_${id}_raw_resume" python eval_jit.py --ckpt="$dir/ckpt.pt" --data_dir=$DATA --phema_std=0 --ema=0 --sweep_num_images=10000 \
        --final_num_images=10000 --out_dir="$dir/eval_diag_raw_resume" $GUIDE --cfgs=4.0,6.0 --seed=1
    step "diag_${id}_ema_resume" python eval_jit.py --ckpt="$dir/ckpt.pt" --data_dir=$DATA --phema_std=0.02 --sweep_num_images=10000 \
        --final_num_images=10000 --out_dir="$dir/eval_diag_ema_resume" $GUIDE --cfgs=4.0,6.0 --seed=1
}
cooldown b_pixel || exit 1
cooldown tune_pixS_bn128 || exit 1
raw_eval b_pixel; raw_eval tune_pixS_bn128

# ---- summary ---------------------------------------------------------------------------------------------------------------------------
{
echo ">>> pixel plateau diagnostics (FID-10K, fresh samples, seed 1, guidance interval 0.1-1)"
for p in "b_pixel:pixel B, epoch 35" "tune_pixS_bn128:pixel S, epoch 100"; do
    id=${p%%:*}; d=$(rdir $id)
    echo "  ${p#*:}"
    echo "    CFG sweep (EMA 0.02):           $(fids $d/eval_diag_cfg)"
    echo "    best CFG, EMA 0.01:             $(fids $d/eval_diag_ema0.01)"
    echo "    at the resume checkpoint, CFG 4/6: raw $(fids $d/eval_diag_raw_resume) | EMA 0.02 $(fids $d/eval_diag_ema_resume)"
    echo "    best CFG, 100 Heun steps:       $(fids $d/eval_diag_steps100)"
done
for c in $STUDY/runs/cool_*; do
    echo "    $(basename $c) + 10-epoch lr cooldown, at its end: $(fids $c/eval_diag_cfg)"
    echo "        (the same run before the cooldown, CFG 4/6, EMA 0.02: $(fids $(rdir $(basename $c | sed 's/^cool_//; s/_e[0-9]*$//'))/eval_diag_ema_resume))"
done
} | tee "$STUDY/decisions/pixel_plateau_diag.txt"
