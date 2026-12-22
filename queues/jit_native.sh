#!/usr/bin/env bash
# Optional last control. Requires a separate official JiT checkout/environment and ImageFolder.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${JIT_UPSTREAM:?path to pinned JiT checkout}"
: "${IMAGENET_PATH:?path to ImageFolder root with train/}"
repo=$(cd "$JIT_UPSTREAM" && pwd)
images=$(cd "$IMAGENET_PATH" && pwd)
out=$PWD/runs/jit_regression/native_256
[[ -d "$images/train" && -f "$repo/fid_stats/jit_in256_stats.npz" ]]
[[ "$(git -C "$repo" rev-parse HEAD)" == cbc743a2ada5e9762697da2c83f8c4f8379e8c17 ]]
git -C "$repo" diff --quiet HEAD --
ngpu=${NPROC_PER_NODE:-8}
(( ngpu > 0 && 1024 % ngpu == 0 ))
cmd=(torchrun --standalone --nproc_per_node="$ngpu" main_jit.py
     --model JiT-B/16 --img_size 256 --batch_size "$((1024/ngpu))" --lr 0.0002
     --weight_decay 0 --warmup_epochs 5 --epochs 65 --lr_schedule constant
     --P_mean -0.8 --P_std 0.8 --noise_scale 1.0 --proj_dropout 0
     --online_eval --eval_freq 5 --gen_bsz 128 --num_images 10000 --cfg 2.9
     --interval_min 0.1 --interval_max 1.0 --save_last_freq 1
     --data_path "$images" --output_dir "$out" --resume "$out")
printf '%q ' "${cmd[@]}"
printf '\n'
[[ ${1:-} == --execute ]] || exit 0
mkdir -p runs/queue_logs "$out"
exec 9>>runs/queue_logs/gpu.lock
flock 9
cd "$repo"
"${cmd[@]}" 2>&1 | tee -a "$out/native.log"
