#!/usr/bin/env bash
# Run from repo root on the training host. Keep outputs separate from frontier.py.
set -eu
root=${ROOT:-runs/study/runs}
data=${DATA:-/data/in1k_128}
n=${N:-10000}
seed=${SEED:-3}
out=${OUT:-runs/plateau_audit}/n${n}_seed${seed}
for spec in 0.1:1.0:1.0,2.5,3.0,3.5,4.0,4.5 0.1:0.85:2.5,3.0,3.5,4.0,4.5 0.25:1.0:3.0,4.0,5.0,5.5,6.5,8.0 0.25:0.85:3.0,4.0,5.0,5.5,6.5,8.0; do
    IFS=: read -r lo hi scales <<< "$spec"
    for pair in 55:81315 100:137610; do
        run=br_b_pixel_e${pair%:*}
        ckpt=$root/$run/ckpt_${pair#*:}.pt
        cmd=(python eval_jit.py "--ckpt=$ckpt" "--data_dir=$data" --phema_std=0.02
            "--sweep_num_images=$n" "--final_num_images=$n" "--seed=$seed"
            "--interval_min=$lo" "--interval_max=$hi" "--cfgs=$scales"
            "--out_dir=$out/${run}_${lo}_${hi}" --plot=False)
        if [[ ${DRY_RUN:-0} == 1 ]]; then
            printf '%q ' "${cmd[@]}"
            printf '\n'
        else
            "${cmd[@]}"
        fi
    done
done
