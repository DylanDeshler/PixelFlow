#!/bin/bash
# Latent Muon transfer check (queues/latent_transfer.py): four single-GPU W192 runs at once, one per GPU. GPU 0 shares
# runs/queue_logs/gpu.lock with the whole-box queues (pixel B and its scoring), so its arm starts when that frees.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/queue_logs runs/latent_transfer
export NPROC=1
gpu_lock() { [ "$1" = 0 ] && echo runs/queue_logs/gpu.lock || echo "runs/queue_logs/gpu$1.lock"; }
ngpu=$(nvidia-smi -L | wc -l); [ "$ngpu" -ge 1 ] || ngpu=1  # on a smaller box arms share GPUs (same lock: one at a time)
pids=()
for pair in 1:muon_x1 2:muon_x05 3:muon_x2 0:adam_dit; do
    g=${pair%%:*}; arm=${pair#*:}; g=$((g % ngpu))
    CUDA_VISIBLE_DEVICES=$g flock "$(gpu_lock $g)" python queues/latent_transfer.py "$arm" > "runs/latent_transfer/$arm.queue.log" 2>&1 &
    pids+=($!)
done
ok=1
for p in "${pids[@]}"; do wait "$p" || ok=0; done
[ $ok = 1 ] || { echo "latent_transfer: an arm failed (see runs/latent_transfer/*.queue.log)"; exit 1; }
touch runs/queue_logs/latent_transfer.finished
