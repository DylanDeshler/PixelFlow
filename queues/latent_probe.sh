#!/bin/bash
# One latent_transfer.py run on whichever GPU lock frees first (the latent_tok.sh pool worker, standalone): latent_probe.sh NAME.
cd "$(dirname "$0")/.." || exit 1
export NPROC=1
ngpu=$(nvidia-smi -L | wc -l); [ "$ngpu" -ge 1 ] || ngpu=1
gpu_lock() { [ "$1" = 0 ] && echo runs/queue_logs/gpu.lock || echo "runs/queue_logs/gpu$1.lock"; }
log="runs/latent_transfer/${1//[@%]/_}.queue.log"
while true; do
    for ((g = ngpu - 1; g >= 0; g--)); do
        CUDA_VISIBLE_DEVICES=$g flock -n -E 75 "$(gpu_lock $g)" python queues/latent_transfer.py "$1" >> "$log" 2>&1
        rc=$?; [ $rc = 75 ] || exit $rc
    done
    sleep 60
done
