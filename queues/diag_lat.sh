#!/bin/bash
# Does a 10-epoch lr cooldown lift the latent runs as much as the pixel runs? (pixel B -20%, pixel S -8% FID-10K: the constant high lr
# was a noise floor). For the tuned latent W192 run (DiTo-S, epoch 100) and the latent S-width cell (DiTo-S, epoch 35): fresh 10K
# samples (seed 1) at CFG 6 / 9 / 12, post-hoc EMA 0.02, at the run's resume checkpoint; then a branch (cool_*; the originals are not
# touched) resumed with the lr decaying linearly to 0 over 10 epochs, and the same sweep at its end.
# Resumable (done markers in runs/queue_logs). Run from the repo:  bash queues/diag_lat.sh 2>&1 | tee -a runs/queue_logs/diag_lat.log
set -u
DATA=${JIT_DATA_ROOT:-/data}/in1k_128
STUDY=runs/study
Q=runs/queue_logs
GPU_LOCK=$Q/gpu.lock
mkdir -p "$Q"
EVAL="--phema_stds=0.02,0.05,0.10 --phema_dtype=bfloat16 --phema_every_epochs=5 --fid_num_images=10000 --guided_eval=True --converge_tol=0.02 --converge_patience=2 --warmup_updates=500"
LAT_BASE="--data_dir=$DATA --recipe=sit --optimizer_type=muon --patch_size=2 $EVAL --mup_base_width=192 --fid_num_images=2000 --probe_blocks="
CFGS=6.0,9.0,12.0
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
fs = sorted(glob.glob(sys.argv[1] + '/eval_*.json'))
r = json.load(open(fs[-1])) if fs else {'fid': {}}
f = {k: v['fid'] for k, v in (r.get('final') or {}).items() if isinstance(v, dict) and 'fid' in v} or r['fid']
print(' '.join(f'{k}:{float(v):.2f}' for k, v in sorted(f.items(), key=lambda t: float(t[0]))))" "$1"; }
ck_iter() { python -c "import torch, sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['iter_num']))" "$1"; }
sweep() { # step src-id (args) run-dir iter out: the latent eval mode at a post-hoc EMA rebuilt at `iter`, 10K samples per scale
    step "$1" python train_latent.py $LAT_BASE $(cat "$STUDY/args/$2.txt") --out_dir="$3" --init_from=resume --eval_phema=0.02 \
        --eval_at=$4 --fid_num_images=10000 --eval_final_images=0 --eval_out_dir="$5" --eval_cfgs=$CFGS --seed=1
}
cooldown() { # source-id
    local src=$1 it; it=$(cat "$Q/cool_${src}.from" 2>/dev/null || ck_iter "$(rdir $src)/ckpt.pt") || return 1
    echo "$it" > "$Q/cool_${src}.from"
    local e0=$(( it / 1251 )); local id="cool_${src}_e${e0}"; local dir; dir=$(rdir "$id")
    sweep "lat_before_${src}" $src "$(rdir $src)" $it "$(rdir $src)/eval_diag_before" || return 1
    if [ ! -e "$dir/ckpt.pt" ]; then mkdir -p "$dir" && cp "$(rdir $src)/ckpt.pt" "$dir/ckpt.pt"; fi
    step "$id" python train_latent.py $LAT_BASE $(cat "$STUDY/args/$src.txt") --epochs=$(( e0 + 10 )) --eval_every_epochs=10 \
        --converge_tol=0 --cooldown_from=$it --cooldown_updates=12510 --out_dir="$dir" --init_from=resume || return 1
    sweep "${id}_cfg" $src "$dir" $(( it + 12510 )) "$dir/eval_diag_cfg"
}
cooldown tune_lat_lr0.00113 || exit 1
cooldown m_S_w384_frac1 || exit 1

{
echo ">>> latent lr-cooldown check (FID-10K, fresh samples, seed 1, post-hoc EMA 0.02, CFG $CFGS)"
for src in tune_lat_lr0.00113 m_S_w384_frac1; do
    it=$(cat "$Q/cool_${src}.from"); c=$(rdir "cool_${src}_e$(( it / 1251 ))")
    echo "  $src: before (epoch $(( it / 1251 ))): $(fids $(rdir $src)/eval_diag_before)   after a 10-epoch cooldown: $(fids $c/eval_diag_cfg)"
done
} | tee "$STUDY/decisions/latent_cooldown_diag.txt"
