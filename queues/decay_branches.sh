#!/bin/bash
# lr-decay branches for the frontier's decay model (user, 2026-12-15): the constant-lr runs sit on an lr noise floor (a 10-epoch decay:
# pixel B -20%, pixel S -8%, latent S-width -4%, latent W192 -2% FID-10K). Kept checkpoints hold no raw weights or optimizer state, so
# a branch starts from the run's post-hoc EMA 0.02 at that step with a fresh optimizer (train_*.py --branch_src), then decays the lr
# linearly to 0 over 10 epochs (12,510 updates). First a validation against the proper decay of pixel B from its resume checkpoint
# (epoch 55 -> 65: FID-10K 10.11 at CFG 4); more than 5% apart and the queue stops (runs/queue_logs/work.finished says why).
# Then the branches the decay model is fitted on (each run's in-loop guided FID at the branch end vs the constant run's at that epoch).
# Resumable (done markers); box 1's keepalive restarts it after the scheduled stops.
#   bash queues/decay_branches.sh 2>&1 | tee -a runs/queue_logs/work.log
set -u
DATA=${JIT_DATA_ROOT:-/data}/in1k_128
STUDY=runs/study
Q=runs/queue_logs
GPU_LOCK=$Q/gpu.lock
mkdir -p "$Q"
EVAL="--phema_stds=0.02,0.05,0.10 --phema_dtype=bfloat16 --phema_every_epochs=5 --fid_num_images=10000 --guided_eval=True --converge_tol=0.02 --converge_patience=2 --warmup_updates=500"
PIX_BASE="config/jit_in1k_128.py --optimizer_type=muon --data_dir=$DATA $EVAL --diag=False --trend_plots=False --progress_gif=False --mup_base_width=192"
LAT_BASE="--data_dir=$DATA --recipe=sit --optimizer_type=muon --patch_size=2 $EVAL --mup_base_width=192 --fid_num_images=2000 --probe_blocks="
GUIDE="--interval_min=0.1 --interval_max=1.0"
DECAY=12510
rdir() { echo "$STUDY/runs/$1"; }
step() { # name command...: skipped if done
    local name=$1; shift
    [ -e "$Q/$name.done" ] && { echo "skip $name (done)"; return 0; }
    echo "=== $(date '+%F %T') start $name : $*"
    flock "$GPU_LOCK" "$@" 2>&1 | tee "$Q/$name.log"; local rc=${PIPESTATUS[0]}
    echo "=== $(date '+%F %T') end $name (exit $rc)"
    [ "$rc" -eq 0 ] && touch "$Q/$name.done"; return "$rc"
}
finish() { echo "$*" > "$Q/work.finished"; echo "=== $*"; exit 0; }
fids() { python -c "
import glob, json, sys
fs = sorted(glob.glob(sys.argv[1] + '/eval_*.json'))
r = json.load(open(fs[-1])) if fs else {'fid': {}}
f = {k: v['fid'] for k, v in (r.get('final') or {}).items() if isinstance(v, dict) and 'fid' in v} or r['fid']
print(' '.join(f'{k}:{float(v):.2f}' for k, v in sorted(f.items(), key=lambda t: float(t[0]))))" "$1"; }
hydrate() { # read a source run's snapshots and kept checkpoints once, in parallel (first reads of the restored volume are slow)
    [ -e "$Q/hydrated_$1" ] && return 0
    find "$(rdir $1)/phema" "$(rdir $1)" -maxdepth 1 -type f -name '*.pt' -print0 2>/dev/null | xargs -0 -P 16 -n 4 cat > /dev/null
    touch "$Q/hydrated_$1"
}
branch() { # family src-id epoch: a decay branch from the run's kept checkpoint at that epoch; prints nothing, sets $BR_DIR
    local fam=$1 src=$2 e=$3 it; it=$(( e * 1251 ))
    local id="br_${src}_e${e}"; local dir; dir=$(rdir "$id"); BR_DIR=$dir; BR_END=$(( it + DECAY ))
    hydrate $src
    local start="--branch_src=$(rdir $src) --branch_step=$it --branch_std=0.02"
    [ -e "$dir/ckpt.pt" ] && start="--init_from=resume"
    if [ "$fam" = pixel ]; then
        step "$id" python train_jit.py $PIX_BASE $(cat "$STUDY/args/$src.txt") --epochs=$(( e + 10 )) --eval_every_epochs=10 --converge_tol=0 \
            --cooldown_from=$it --cooldown_updates=$DECAY --out_dir="$dir" $start
    else
        step "$id" python train_latent.py $LAT_BASE $(cat "$STUDY/args/$src.txt") --epochs=$(( e + 10 )) --eval_every_epochs=10 --converge_tol=0 \
            --cooldown_from=$it --cooldown_updates=$DECAY --out_dir="$dir" $start
    fi
}

# ---- validation: a branch from pixel B's epoch-55 EMA vs the proper decay from its resume checkpoint (cool_b_pixel_e55) -------------
branch pixel b_pixel 55 || exit 1
step "br_b_pixel_e55_cfg" python eval_jit.py --ckpt="$BR_DIR/ckpt_$BR_END.pt" --data_dir=$DATA --phema_std=0.02 --sweep_num_images=10000 \
    --final_num_images=10000 --out_dir="$BR_DIR/eval_diag_cfg" $GUIDE --cfgs=3.0,4.0,6.0 --seed=1 --plot=False || exit 1
if [ ! -e "$Q/branch_validation.txt" ]; then
    v=$(python -c "
import sys
a = {k: float(v) for k, v in (x.split(':') for x in sys.argv[1].split())}; b = {k: float(v) for k, v in (x.split(':') for x in sys.argv[2].split())}
ba, bb = min(a.values()), min(b.values())
print(f'{ba:.2f} {bb:.2f} {ba / bb - 1:+.3f}')" "$(fids $BR_DIR/eval_diag_cfg)" "$(fids $(rdir cool_b_pixel_e55)/eval_diag_cfg)")
    echo "branch from EMA + fresh optimizer vs proper decay (pixel B, epoch 55 -> 65; best FID-10K, branch / proper / gap): $v" | tee "$Q/branch_validation.txt"
fi
gap=$(awk '{print $NF}' "$Q/branch_validation.txt" | tr -d '+-'); gap=${gap:-1}
python -c "import sys; sys.exit(0 if float('$gap') <= 0.05 else 1)" \
    || finish "stopped after validation: a branch from the post-hoc EMA with a fresh optimizer is more than 5% from the proper decay ($(cat $Q/branch_validation.txt))"

# ---- the branches the decay model is fitted on -------------------------------------------------------------------------------------
branch pixel b_pixel 25 || exit 1
branch pixel b_pixel 40 || exit 1
branch latent m_S_w384_frac1 20 || exit 1
branch pixel tune_pixS_bn128 50 || exit 1
branch latent tune_lat_lr0.00113 50 || exit 1
finish "all decay branches done: $(ls -d $STUDY/runs/br_* | xargs -n1 basename | tr '\n' ' ')"
