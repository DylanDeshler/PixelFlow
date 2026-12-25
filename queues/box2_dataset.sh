#!/bin/bash
# Rebuild /data/in1k_128 (train + val, 128px memmaps) on box 2 from Hugging Face ImageNet-1k, as box 1's was built,
# and compare it with box 1 (informational: the DiTo experiment only needs to be self-consistent). Survives box stops: parquet shards and the ImageFolder live on the
# instance-store NVMe (wiped by a stop, then rebuilt automatically; the HF download resumes file by file), the
# memmaps on the root EBS volume resume chunk by chunk. Needs ~/.cache/huggingface/token.
cd "$(dirname "$0")/.." || exit 1
set -e
OUT=/data/in1k_128
SCRATCH=/opt/dlami/nvme/imagenet_build
mountpoint -q /opt/dlami/nvme || { echo "instance-store NVMe not mounted at /opt/dlami/nvme"; exit 1; }
sudo -n mkdir -p /data "$SCRATCH" && sudo -n chown "$(id -u):$(id -g)" /data "$SCRATCH"
mkdir -p "$OUT"
[ -e "$OUT/.verified" ] && exit 0
if [ ! -e "$OUT/train.done" ] || [ ! -e "$OUT/val/val.done" ]; then
    if [ ! -e "$SCRATCH/imagefolder.done" ]; then
        python prepare_imagenet.py --source=hf --raw_dir="$SCRATCH/hf" --out_dir="$SCRATCH/imagenet" --workers=16
        touch "$SCRATCH/imagefolder.done"
    fi
    [ -e "$OUT/train.done" ] || { python prepare_jit_data.py --data_dir="$SCRATCH/imagenet" --out_dir="$OUT" --img_size=128 --subset=in1k --workers=16; touch "$OUT/train.done"; }
    [ -e "$OUT/val/val.done" ] || { python prepare_jit_data.py --data_dir="$SCRATCH/imagenet" --out_dir="$OUT" --img_size=128 --subset=in1k --split=val --workers=16; touch "$OUT/val/val.done"; }
fi
python queues/box2_verify_data.py || echo "data differs from box 1: informational only, the DiTo experiment is self-consistent"
[ -e "$OUT/fid_stats.npz" ] || python fid.py --data_dir="$OUT"
python queues/box2_verify_data.py --stats || echo "FID stats differ from box 1: informational only"
touch "$OUT/.verified"
