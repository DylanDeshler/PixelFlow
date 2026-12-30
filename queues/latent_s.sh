#!/bin/bash
# S-width check of the latent Muon transfer (queues/latent_transfer.py ARM@384): muon_x1 and muon_x2 at width 384, one per
# GPU on GPUs 0 and 1 (the W192 arms that finished first freed them). Resumable; touches latent_s.finished.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/queue_logs runs/latent_transfer
export NPROC=1
ngpu=$(nvidia-smi -L | wc -l); [ "$ngpu" -ge 1 ] || ngpu=1
gpu_lock() { [ "$1" = 0 ] && echo runs/queue_logs/gpu.lock || echo "runs/queue_logs/gpu$1.lock"; }
pids=()
for pair in 0:muon_x1@384 1:muon_x2@384; do
    g=${pair%%:*}; arm=${pair#*:}; g=$((g % ngpu))
    CUDA_VISIBLE_DEVICES=$g flock "$(gpu_lock $g)" python queues/latent_transfer.py "$arm" > "runs/latent_transfer/${arm/@/_w}.queue.log" 2>&1 &
    pids+=($!)
done
ok=1
for p in "${pids[@]}"; do wait "$p" || ok=0; done
[ $ok = 1 ] || { echo "latent_s: an arm failed (see runs/latent_transfer/*_w384.queue.log)"; exit 1; }
touch runs/queue_logs/latent_s.finished
