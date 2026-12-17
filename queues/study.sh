#!/usr/bin/env bash
# The pixels-vs-DiTo-latents allocation study (plan of 2026-11-26, lean tuning of 2026-11-27), end to end, resumable: rerun
# this script after any interruption and it skips finished steps, resumes interrupted training from its last checkpoint and
# re-reads every decision it already made (runs/study/decisions/*.txt; delete one to redo that decision and what follows).
# Question: at a given data size and TOTAL TRAINING compute (tokenizer training + dataset encoding + generator training;
# inference is not part of this study), are pixels or DiTo latents the better conditional generator, and what allocation
# (generator size, training length, tokenizer investment) is best? Predicted from widths up to S, validated at B.
#
# Fixed: 128px center crops + flips; generators batch 1024, 500-update warm-up then constant lr, Muon (match_rms_adamw: the
# AdamW lr carries over) + AdamW side groups, with muP-style width transfer from base width 192 (--mup_base_width: matrices whose
# fan-in grows with width train at lr x 192 / width and wd x width / 192; tables, input projections, vectors keep theirs), so the
# hyperparameters tuned at W192 transfer to W256, S and B (D6 confirms it at S); W192 runs are unaffected (multipliers 1). Pixel generator: JiT /16, clean-image prediction. Latent generator: the same
# blocks on DiTo f8c4 latents (4 x 16 x 16, patch 2) with the SiT / DiT recipe the DiTo authors use for their latent model
# (velocity prediction, uniform t, flow matching, AdamW 1e-4 at batch 256 -> its own lr search here at batch 1024). DiTo
# trained as the paper (dito_model.py) at batch 64, Muon from the paper's AdamW lr. Widths W192 / W256 / S (12 x 192 / 256 /
# 384, heads of 64); B (12 x 768) held out. Data N, N/2, N/4, N/8 (nested, class-stratified: subsets.py).
# Full runs: 100 full-data epochs (subsets: the same number of updates), earlier only if the curve flattens (< 2% over the
# last third at 2 consecutive evals). Every eval (every 5 full-data epochs) of every run: unguided FID-10k AND guided FID-2K
# (post-hoc EMA 0.10, used directly; a 6-scale CFG search the first time, then the previous best scale +- 0.5), a kept
# checkpoint, post-hoc EMA snapshots (sigma_rel 0.02 / 0.05 / 0.10, bfloat16), and predictions of the converged (epoch-100)
# unguided and guided FID (predict_fid.py). End of every run: CFG search (6 scales, 2K, EMA 0.10), then post-hoc EMA 0.02 /
# 0.05 at that scale, then the best pair re-scored at FID-10K on fresh samples (B and seeds: also fresh FID-50K). Nothing
# else is scored after training.
# Tuning candidates (every search below): train with the same in-loop evals and stop when their predicted converged guided
# FID has settled (< 2% change between consecutive evals, twice; after 20, by 50 full-data epochs) or, after 20, when it is
# > 10% worse than the search's best so far. Ranked by that prediction (tune_rank.py); the winner resumes to 100 epochs and is
# its matrix cell (nothing trained twice); its prediction is checked against what it reaches (prediction_check.json).
# Searches: learning rate like the CFG search (hp_search.py: from the literature value, x2 until bracketed, then log
# bisection toward the better neighbour); weight decay as the averaging timescale tau = 1 / (lr wd) in full runs (none, tau = 1,
# then 0.25 or 4; every run gets wd = 1 / (lr tau T), so lr x wd transfers across widths and data sizes).
# Decisions, in order (runs/study/decisions/):
#   D1  conditioning: in-context (conditioning.sh's run, lr 1e-4, noise 1.0) vs one KV-prefix run at the same setting, full
#       runs; final guided FID at matched training compute (the costlier arm's kept checkpoint), within 2% -> the cheaper arm
#   D2  pixel noise scale: 0.5 vs 1.0 (conditioning.sh's two finished in-context runs), final guided FID
#   D3  pixel lr (W192): from 2e-4 (JiT's AdamW lr at batch 1024, kept by Muon match_rms), $LR_BUDGET candidates (1e-4 = the conditioning
#       run when it has the same setting)
#   D4  pixel weight decay (W192): 2 candidates
#   D5  pixel bottleneck at S: proportional 64 vs fixed 128 (earlier 20-epoch evidence: 77.85 vs 82.69), 2 candidates
#   D6  muP transfer check at S: D5's winner (W192's lr, transferred) vs D3's runner-up lr, also transferred, 1 candidate;
#       if the runner-up wins, transfer is imperfect at that ratio and its lr is used for W256, S and B
#   D7  tokenizer lr, tuned at DiTo-S only (batch 64 as the paper; post-hoc EMA): from 1e-4 (the paper's), up to $LR_BUDGET candidates (as the generators) ranked
#       on predicted rFID-2K at 100k updates; each trains until that prediction settles (18.75k-75k updates, in-loop rFID-2K every
#       6.25k), stopped early once 10% worse than the best so far. Used unchanged at every tokenizer size (tune small, use big)
#   Tokenizer axis: DiTo-S (D7's winner) and DiTo-B at that lr, each trained until its prediction settles; their rFID curves fit
#       the tokenizer law r(size, updates). Link runs (W192 latent) fit how generation follows rFID, chosen sequentially
#       (link_plan.py): each size's last checkpoint (free: tuned run / grid cell), then 1-2 checkpoints in the widest rFID gap;
#       then a cheap-end bisection over DiTo-S's earlier checkpoints for the cheapest within 3% of its last (is it over-trained?)
#   D8  latent lr (W192, full data, DiTo-S): from 2e-4 (SiT / DiTo's AdamW 1e-4 at batch 256, sqrt batch scaling; Muon), 4
#   D9  latent weight decay: 2 candidates
#   D9b anchor (off by default, RUN_ANCHOR=1; after the tokenizer axis): the W192 latent generator on MAR's KL-16, vs DiTo at equal rFID
#       (their FID-vs-rFID line read at KL-16's rFID); DiTo more than 10% worse stops the study (a latent-space artifact)
#   D10 N/8 lr per family (W192): from the full-data lr, 3 candidates each (N/4, N/2: the full-data lr)
# Order (the hypothesis at full data as early as possible): D1-D9 (all tuning on full data, tokenizers at DiTo-S), the tokenizer
# axis and its probes, then the FULL-DATA STUDY: its matrix (N x {W192, W256, S} x {pixel, latent on DiTo-S, latent on DiTo-B};
# tuning winners reused as cells), the frontier (with the tokenizer term: the crossover forecast over tokenizer x generator
# compute), B forecasts frozen, B (pixel, latent per tokenizer size) and its validation. Only then the smaller data sizes: a
# DiTo-S per subset, D10, their matrices (x {W192, S}), the frontier over all data; then seeds (RUN_SEEDS=1), L (RUN_L=1).
# Matrix cells are predicted too: each trains until its predicted converged guided FID settles (>= 20 epochs), and is extended
# to the full 100 epochs only where the pixel-vs-latent decision could depend on it (extend_plan.py: where the two families'
# best predicted guided FIDs over total training compute are within 10% and the budget lies past what the run measured).
#
#   tmux new -s study
#   bash queues/study.sh 2>&1 | tee -a runs/queue_logs/queue_study.log
#   TOK_SIZES="S B L" bash queues/study.sh ... # the tokenizer axis (default S B; B ~3x DiTo-S's training compute per update)
set -u
DATA=${JIT_DATA_ROOT:-/data}/in1k_128
STUDY=${STUDY:-runs/study}
TOK_TUNE_SIZE=${TOK_TUNE_SIZE:-S} # tokenizer hyperparameters are tuned at this size (tune small) ...
TOK_SIZES=${TOK_SIZES:-S B}       # ... and used at every size of the tokenizer axis (use big): the frontier's tokenizer term
RUN_SEEDS=${RUN_SEEDS:-0} # extra seeds for B (doubles B's cost): off (user, 2026-12-09)
RUN_L=${RUN_L:-0}
RUN_ANCHOR=${RUN_ANCHOR:-0} # the MAR KL-16 anchor (D9b), set aside for now
FRACS="1 0.5 0.25 0.125"
mkdir -p runs/queue_logs "$STUDY/decisions" "$STUDY/args" "$STUDY/runs"
GPU_LOCK=runs/queue_logs/gpu.lock
D=$STUDY/decisions
source queues/fast_data.sh # the image arrays on local NVMe for this queue (removed on exit; falls back to $DATA)
CAP=100 # full-data epochs (subsets: the same number of updates): a full run, unless the curve flattens first
TUNE=20 # full-data epochs of a tuning candidate
TOK_TARGET=100000 # tokenizer updates at which predicted rFID is compared and settles (batch 64, as the paper)
TOK_MIN=18750 # every tokenizer trains until its predicted rFID at TOK_TARGET settles: at least TOK_MIN updates, at most TOK_MAX
TOK_MAX=75000
TOK_EVERY=6250 # in-loop rFID-2K every this many updates (prediction floor: real FID-2K, as the generators' guided FID-2K)
EVAL="--phema_stds=0.02,0.05,0.10 --phema_dtype=bfloat16 --phema_every_epochs=5 --fid_num_images=10000 --guided_eval=True --converge_tol=0.02 --converge_patience=2 --warmup_updates=500" # (convergence stop: on the in-loop guided FID curve)
PIX_BASE="config/jit_in1k_128.py --optimizer_type=muon --data_dir=$DATA $EVAL --diag=False --trend_plots=False --progress_gif=False --mup_base_width=192" # (the diagnostic suite does not feed the study)
LAT_BASE="--data_dir=$DATA --recipe=sit --optimizer_type=muon --patch_size=2 $EVAL --mup_base_width=192 --fid_num_images=2000 --probe_blocks=" # SiT / DiT objective (v, uniform t), Muon
# (latent in-loop evals: every image is decoded by DiTo's 50-step UNet, ~5 TFLOPs each, so the unguided FID is 2K and the probe
#  diagnostics are off; the guided FID-2K that drives the decisions is unchanged, final evaluations pass their own sample counts)
width_flags() { echo "--hidden_size=$1 --num_heads=$(( $1 / 64 ))"; }
len_flags() { # epochs data-fraction -> run length, eval spacing and minimum length in full-data epochs (subsets: same updates)
    python -c "e, f = float('$1'), float('$2'); print(f'--epochs={int(round(e / f))} --eval_every_epochs={int(round(5 / f))} --converge_min_epochs={int(round(20 / f))}' + ('' if f >= 1 else f' --train_frac={f:g}'))"
}
length_flags() { len_flags $CAP "$1"; }

# ---- machinery ------------------------------------------------------------------------------------------------------------
step() { # step name command...: skipped if done; output to its log and the screen; interrupted training resumes
    local name=$1; shift
    local log="runs/queue_logs/$name.log" done="runs/queue_logs/$name.done"
    if [ -e "$done" ]; then echo "skip $name (done)"; return; fi
    # disk guard: a checkpoint write that fails half way corrupts the resume point; stop cleanly instead (nothing is deleted)
    local free_gb; free_gb=$(df -Pk . | awk 'NR == 2 {print int($4 / 1048576)}')
    if [ -n "$free_gb" ] && [ "$free_gb" -lt "${MIN_FREE_GB:-25}" ]; then
        echo "=== only ${free_gb} GB free (< MIN_FREE_GB=${MIN_FREE_GB:-25}): stopping before $name; free space, then rerun to continue"; exit 1
    fi
    local extra=() mode=">"
    case "$2" in train_jit.py|train_latent.py|train_dito.py)
        if [ -e "$log" ]; then
            local dir; dir=$(grep -m1 '^run:  ' "$log" | sed 's/^run:  //')
            if [ -n "$dir" ] && [ -e "$dir/ckpt.pt" ]; then extra=(--init_from=resume); mode=">>"; fi
        fi ;;
    esac
    echo "=== $(date '+%F %T') start $name ${extra[*]+${extra[*]}}: $*"
    local guarded=(flock "$GPU_LOCK" bash -c '[ -e "$0" ] && exit 0; exec "$@"' "$done" "$@" ${extra[@]+"${extra[@]}"})
    local tee_args=(); [ "$mode" = ">>" ] && tee_args=(-a)
    "${guarded[@]}" 2>&1 | tee ${tee_args[@]+"${tee_args[@]}"} "$log"
    local rc=${PIPESTATUS[0]}
    [ $rc -eq 0 ] && touch "$done"
    echo "$rc" > "runs/queue_logs/$name.rc" # the step's last exit code (read by cand_check)
    echo "=== $(date '+%F %T') end $name (exit $rc)"
}
done_ok() { [ -e "runs/queue_logs/$1.done" ]; }
need() { for s in "$@"; do done_ok "$s" || { echo "=== waiting on $s (not finished): stopping here; rerun to continue"; exit 1; }; done; }
rdir() { echo "$STUDY/runs/$1"; }
eval_fid() { # an evaluation directory's re-scored FID (or the search's best)
    python -c "
import json, glob, sys
fs = glob.glob(sys.argv[1] + '/eval_*.json')
if not fs: print(''); sys.exit()
r = json.load(open(fs[0])); f = r.get('final', {})
v = [x['fid'] for x in f.values() if isinstance(x, dict) and 'fid' in x] or list(r['fid'].values())
print(min(v))" "$1"
}
eval_cfg() { python -c "import json, glob, sys; print(json.load(open(glob.glob(sys.argv[1] + '/eval_*.json')[0]))['best_fid_cfg'])" "$1"; }
lt() { python -c "import sys; sys.exit(0 if float('$1') < float('$2') else 1)"; }
final_iter() { python -c "
import glob, re, sys
its = [int(re.search(r'diag_(\d+)\.json$', f).group(1)) for f in glob.glob(sys.argv[1] + '/diagnostics/diag_*.json')]
print(max(its) if its else '')" "$1"; }
decide() { # name what id... : the run whose final evaluation has the lowest FID-10K; stored as "id fid"
    local f=$D/$1.txt what=$2; shift 2
    if [ -e "$f" ]; then cat "$f"; return; fi
    local best="" bf="" id v
    for id in "$@"; do
        v=$(eval_fid "$(rdir "$id")/eval_final")
        [ -n "$v" ] || { echo "=== $what: $id has no final evaluation yet; stopping" >&2; exit 1; }
        echo "    $id: FID-10K $v" >&2
        if [ -z "$bf" ] || lt "$v" "$bf"; then best=$id; bf=$v; fi
    done
    echo "$best $bf" | tee "$f"
    echo ">>> $what: $best (FID-10K $bf)" >&2
}

# generator runs: a run = id + family + args file; the args rebuild the network for its evaluations
train_gen() { # id family(pixel|latent) args...: a full run, then its final evaluation
    local id=$1 fam=$2; shift 2
    local dir; dir=$(rdir "$id")
    echo "$*" > "$STUDY/args/$id.txt"
    if [ "$fam" = pixel ]; then step "$id" python train_jit.py $PIX_BASE "$@" --out_dir="$dir"
    else step "$id" python train_latent.py $LAT_BASE "$@" --out_dir="$dir"; fi
    done_ok "$id" || return 1
    final_eval "$id" "$fam"
}
# CFG is applied only for t in [0.1, 1] (JiT's guidance interval) in every evaluation: both trainers' in-loop evals and train_latent's
# final evals use it by default; eval_jit.py defaults to the whole trajectory, so the pixel final evals pass it. EV versions the final
# evaluations' step names: evaluations made before eval_jit got the interval (whole-trajectory guidance) are redone.
GUIDE_INTERVAL="--interval_min=0.1 --interval_max=1.0"
EV=g
eval_one() { # step id family ckpt-iter sigma n-search n-final out-dir [extra]: one guided search (or a fixed scale)
    local name=$1 id=$2 fam=$3 it=$4 sig=$5 ns=$6 nf=$7 out=$8 extra=${9:-}
    local dir; dir=$(rdir "$id")
    if [ "$fam" = pixel ]; then
        step "$name" python eval_jit.py --ckpt="$dir/ckpt_$it.pt" --data_dir=$DATA --phema_std=$sig --sweep_num_images=$ns \
            --final_num_images=$nf --out_dir="$out" $GUIDE_INTERVAL $extra
    else
        step "$name" python train_latent.py $LAT_BASE $(cat "$STUDY/args/$id.txt") --out_dir="$dir" --init_from=resume --eval_phema=$sig \
            --eval_at=$it --fid_num_images=$ns --eval_final_images=$([ "$nf" -gt "$ns" ] && echo "$nf" || echo 0) --eval_out_dir="$out" $extra
    fi
}
final_eval() { # id family [ckpt-iter] [tag]: CFG first (6-scale search, 2K, post-hoc EMA 0.10), then the post-hoc EMA (0.02 / 0.05)
               # at that scale, then the best pair re-scored at FID-10K on fresh samples -> {run}/eval_{tag}, {tag}_choice.txt
    local id=$1 fam=$2 dir; dir=$(rdir "$id")
    local it=${3:-$(final_iter "$dir")} tag=${4:-final}
    eval_one "${id}_${tag}${it}${EV}_cfg" "$id" "$fam" "$it" 0.10 2000 2000 "$dir/eval_${tag}_cfg" "--cfg_search=6"
    local c; c=$(eval_cfg "$dir/eval_${tag}_cfg") || return 1
    local fixed; fixed=$([ "$fam" = pixel ] && echo "--cfgs=$c" || echo "--eval_cfgs=$c")
    local bs=0.10 bf s v; bf=$(eval_fid "$dir/eval_${tag}_cfg")
    for s in 0.02 0.05; do
        eval_one "${id}_${tag}${it}${EV}_ema$s" "$id" "$fam" "$it" "$s" 2000 2000 "$dir/eval_${tag}_ema$s" "$fixed"
        v=$(eval_fid "$dir/eval_${tag}_ema$s"); [ -n "$v" ] || return 1
        if lt "$v" "$bf"; then bf=$v; bs=$s; fi
    done
    eval_one "${id}_${tag}${it}${EV}" "$id" "$fam" "$it" "$bs" 10000 10000 "$dir/eval_$tag" "$fixed --seed=1"
    done_ok "${id}_${tag}${it}${EV}" || return 1
    echo "$bs $c" > "$dir/${tag}_choice.txt"
    echo "$it$EV" > "$dir/${tag}_at.txt"
}
final_done() { # id: its final evaluation is at its current last checkpoint
    local dir; dir=$(rdir "$1")
    [ -e "$dir/final_at.txt" ] && [ "$(cat "$dir/final_at.txt")" = "$(final_iter "$dir")$EV" ]
}
fid50k() { # id family: fresh FID-50K at the final choice (seed 2)
    local id=$1 fam=$2 dir; dir=$(rdir "$id")
    final_done "$id" || return 1
    read -r s c < "$dir/final_choice.txt"
    local it; it=$(final_iter "$dir")
    if [ "$fam" = pixel ]; then eval_one "${id}_50k" "$id" pixel "$it" "$s" 50000 50000 "$dir/eval_50k" "--cfgs=$c --seed=2"
    else eval_one "${id}_50k" "$id" latent "$it" "$s" 50000 50000 "$dir/eval_50k" "--eval_cfgs=$c --seed=2"; fi
}
decay_end() { # id family: an lr-decay branch from the run's end (user, 2026-12-16: the constant lr sits on a noise floor; frontier.py's
               # decay model). Kept checkpoints hold no optimizer state, so the branch starts from the post-hoc EMA 0.02 at the run's last
               # kept step with a fresh optimizer (validated: 1.4% from a proper decay, pixel B epoch 55 -> 65) and decays the lr linearly
               # to 0 over 10 epochs. Then FID-10K (fresh samples, seed 1) of the branch's end and of the run's end, each at CFG 2/3, 1 and
               # 3/2 x the run's final scale (bracketing: the W192 pair's best sat at the grid edge) and at post-hoc EMA 0.02 and the run's
               # final EMA (a long EMA is itself part of what a decay buys: comparing at 0.02 only handicaps the constant run); each side
               # takes its best. frontier.py moves the constant side 10 epochs along the run's own curve (br_<id>_e<E>)
    local id=$1 fam=$2 dir; dir=$(rdir "$id")
    local it; it=$(final_iter "$dir")
    [ -n "$it" ] && [ $(( it % 1251 )) -eq 0 ] || { echo "=== decay_end $id: no full-data final step ($it)"; return 1; }
    local e=$(( it / 1251 )) end=$(( it + 12510 )); local br=br_${id}_e$e; local bdir; bdir=$(rdir "$br")
    local sc c; read -r sc c < "$dir/final_choice.txt" || return 1
    local cfgs; cfgs=$(python -c "c = float('$c'); print(f'{c * 2 / 3:.3g},{c:.4g},{c * 1.5:.3g}')")
    local start="--branch_src=$dir --branch_step=$it --branch_std=0.02"
    [ -e "$bdir/ckpt.pt" ] && start="--init_from=resume"
    if [ "$fam" = pixel ]; then
        step "$br" python train_jit.py $PIX_BASE $(cat "$STUDY/args/$id.txt") --epochs=$(( e + 10 )) --eval_every_epochs=10 --converge_tol=0 \
            --cooldown_from=$it --cooldown_updates=12510 --out_dir="$bdir" $start || return 1
    else
        step "$br" python train_latent.py $LAT_BASE $(cat "$STUDY/args/$id.txt") --epochs=$(( e + 10 )) --eval_every_epochs=10 --converge_tol=0 \
            --cooldown_from=$it --cooldown_updates=12510 --out_dir="$bdir" $start || return 1
    fi
    local sig
    for sig in $(echo 0.02 "$sc" | tr ' ' '\n' | sort -u); do
        if [ "$fam" = pixel ]; then
            step "${br}_dec10k_s$sig" python eval_jit.py --ckpt="$bdir/ckpt_$end.pt" --data_dir=$DATA --phema_std=$sig --sweep_num_images=10000 \
                --final_num_images=10000 --out_dir="$bdir/eval_dec10k_s$sig" $GUIDE_INTERVAL --cfgs=$cfgs --seed=1 --plot=False || return 1
            step "${br}_const10k_s$sig" python eval_jit.py --ckpt="$dir/ckpt_$it.pt" --data_dir=$DATA --phema_std=$sig --sweep_num_images=10000 \
                --final_num_images=10000 --out_dir="$dir/eval_const10k_e${e}_s$sig" $GUIDE_INTERVAL --cfgs=$cfgs --seed=1 --plot=False || return 1
        else
            step "${br}_dec10k_s$sig" python train_latent.py $LAT_BASE $(cat "$STUDY/args/$id.txt") --out_dir="$bdir" --init_from=resume --eval_phema=$sig \
                --eval_at=$end --fid_num_images=10000 --eval_final_images=0 --eval_out_dir="$bdir/eval_dec10k_s$sig" --eval_cfgs=$cfgs --seed=1 || return 1
            step "${br}_const10k_s$sig" python train_latent.py $LAT_BASE $(cat "$STUDY/args/$id.txt") --out_dir="$dir" --init_from=resume --eval_phema=$sig \
                --eval_at=$it --fid_num_images=10000 --eval_final_images=0 --eval_out_dir="$dir/eval_const10k_e${e}_s$sig" --eval_cfgs=$cfgs --seed=1 || return 1
        fi
    done
}
manifest() { # id family width frac tokenizer-ckpt|-: one line per discovery / validation run (frontier.py)
    local m=$STUDY/manifest.jsonl
    grep -q "\"id\": \"$1\"" "$m" 2>/dev/null && return
    python -c "
import json, sys
id_, fam, w, frac, tok = sys.argv[1:6]
rec = {'id': id_, 'family': fam, 'width': int(w), 'data_frac': float(frac), 'run': sys.argv[6], 'tokenizer': None if tok == '-' else tok,
       'tokenizer_pflops': 0.0, 'encode_pflops': 0.0}
if tok != '-': # the latent run's own record of its tokenizer's measured training compute and the dataset encoding (train_latent.py)
    cfg = json.load(open(sys.argv[6] + '/config.json'))['resolved']
    rec['tokenizer_pflops'] = cfg.get('vae_train_pflops', 0.0)
    rec['encode_pflops'] = cfg.get('cached_encoding_pflops', 0.0)
print(json.dumps(rec))" "$1" "$2" "$3" "$4" "$5" "$(rdir "$1")" >> "$m"
}

# ---- 0. subsets, preflight ---------------------------------------------------------------------------------------------------
step study_subsets python subsets.py --data_dir=$DATA --fracs=1,0.5,0.25,0.125
step study_real_floor python latent_rfid.py --data_dir=$DATA --real_only --num_images=2000 # the pixel runs' prediction floor (FID-2K of real images)
if [ "${PREFLIGHT:-1}" = 1 ]; then # every new code path for a few minutes, so a crash shows now rather than days in (runs/study/preflight)
    P=$STUDY/preflight
    step pre_pixel python train_jit.py $PIX_BASE $(width_flags 192) --kv_prefix_len=32 --kv_prefix_class_tokens=True --aux_lr_mult=0.5 \
        --train_frac=0.125 --max_updates=200 --eval_every_epochs=1000 --budget_keep=1/2,1 --fid_num_images=1000 --out_dir=$P/pixel
    step pre_pixel_eval python eval_jit.py --ckpt=$P/pixel/ckpt_200.pt --data_dir=$DATA --phema_std=0.10 --cfg_search=3 $GUIDE_INTERVAL \
        --sweep_num_images=1000 --final_num_images=2000 --out_dir=$P/pixel/eval
    step pre_dito python train_dito.py --data_dir=$DATA --size=$TOK_TUNE_SIZE --max_updates=400 --eval_every=200 --eval_images=1000 \
        --converge_tol=0.02 --converge_min_updates=200 --out_dir=$P/dito
    step pre_latents python prepare_latents.py --data_dir=$DATA --vae=dito:$P/dito/ckpt_400.pt
    step pre_latent python train_latent.py $LAT_BASE $(width_flags 192) --vae=dito:$P/dito/ckpt_400.pt --kv_prefix_len=32 \
        --kv_prefix_class_tokens=True --prediction=x --dropout=0.1 --train_frac=0.125 --max_updates=200 --eval_every_epochs=1000 \
        --budget_keep=1/2,1 --fid_num_images=1000 --out_dir=$P/latent
    step pre_latent_eval python train_latent.py $LAT_BASE $(width_flags 192) --vae=dito:$P/dito/ckpt_400.pt --kv_prefix_len=32 \
        --kv_prefix_class_tokens=True --prediction=x --dropout=0.1 --train_frac=0.125 --out_dir=$P/latent --init_from=resume \
        --eval_phema=0.10 --eval_at=200 --cfg_search=3 --fid_num_images=1000 --eval_final_images=2000 --eval_out_dir=$P/latent/eval
    need pre_pixel pre_pixel_eval pre_dito pre_latents pre_latent pre_latent_eval
    echo "=== preflight passed (delete runs/queue_logs/pre_*.done to rerun it; PREFLIGHT=0 skips it)"
fi

# ---- tuning machinery -------------------------------------------------------------------------------------------------------
# A tuning candidate trains with in-loop guided FID at every eval and stops when its predicted converged (epoch-100) guided FID
# has settled (< 2% change between consecutive evals, twice), after 20 and by 50 full-data epochs, or as soon as (after 20) its
# prediction is > 10% worse than the best finished candidate of the same search. Candidates are ranked by that prediction
# (tune_rank.py); the winner resumes to the full 100 epochs and becomes its matrix cell. Nothing is scored after training
# except each finished run's final evaluation.
SETTLE="--settle_tol=0.02 --settle_patience=2 --settle_min_epochs=20 --settle_max_epochs=50"
CAND_MAX=50
KILL=1.10
short() { # id family frac kill(or 0) args...: a tuning candidate
    local id=$1 fam=$2 frac=$3 kill=$4; shift 4
    echo "$*" > "$STUDY/args/$id.txt"
    local k=""; python -c "import sys; sys.exit(0 if float('$kill') > 0 else 1)" && k="--settle_kill=$kill"
    if [ "$fam" = pixel ]; then step "$id" python train_jit.py $PIX_BASE "$@" $(len_flags $CAND_MAX $frac) $SETTLE $k --out_dir="$(rdir "$id")"
    else step "$id" python train_latent.py $LAT_BASE "$@" $(len_flags $CAND_MAX $frac) $SETTLE $k --out_dir="$(rdir "$id")"; fi
}
cand_check() { # id: a tuning candidate's state from its records: finished (settled.json, written by the trainer whenever a candidate
               # stops: prediction settled, clearly worse than the search's best, or its cap) -> prints why, returns 0; otherwise prints
               # its last exit code and log, returns 1 (called right after the candidate ran, so not finished = it failed this time)
    local id=$1 d; d=$(rdir "$1")
    if [ -e "$d/settled.json" ]; then
        python -c "import json, sys; s = json.load(open(sys.argv[1])); print(f'>>> candidate {sys.argv[2]}: finished at {s.get(\"epochs\", s.get(\"iter\", 0)):.0f} ({s[\"reason\"]}); predicted {s.get(\"pred_guided\", s.get(\"pred_rfid\"))}')" "$d/settled.json" "$id" >&2
        return 0
    fi
    echo "=== candidate $id has not finished: last exit $(cat "runs/queue_logs/$id.rc" 2>/dev/null || echo 'none (never ran)'); see runs/queue_logs/$id.log" >&2
    return 1
}
kill_at() { # candidate ids...: KILL x the best predicted converged guided FID among those that have finished (0 if none)
    python -c "
import sys, os, predict_fid
best = None
for i in sys.argv[2:]:
    d = os.path.join(sys.argv[1], 'runs', i)
    if not os.path.exists(os.path.join(d, 'config.json')): continue
    p = predict_fid.predict(predict_fid.history(d, 'val/guided_fid', $CAND_MAX), $CAP, predict_fid.floor_of(d))
    if p is not None and (best is None or p < best): best = p
print(best * $KILL if best else 0)" "$STUDY" "$@"
}
rank() { # name id...: the candidate with the best predicted converged guided FID (tune_rank.py); prints its id
    local name=$1; shift
    # a recorded decision is reused only if it ranked exactly these candidates (a search that grew re-ranks)
    [ -e "$D/$name.txt" ] && python -c "import json, sys; sys.exit(0 if sorted(r['id'] for r in json.load(open('$D/$name.json'))['rows']) == sorted(sys.argv[1:]) else 1)" "$@" \
        || python tune_rank.py --study=$STUDY --name=$name --target_epochs=$CAP --max_epochs=$CAND_MAX "$@" >&2 || return 1
    cut -d' ' -f1 "$D/$name.txt"
}
extend() { # id family frac [decision name]: resume a winning candidate to full length, its final evaluation, the prediction check
    local id=$1 fam=$2 frac=$3 name=${4:-} dir; dir=$(rdir "$id")
    if [ "$fam" = pixel ]; then step "${id}_full" python train_jit.py $PIX_BASE $(cat "$STUDY/args/$id.txt") $(length_flags $frac) --out_dir="$dir" --init_from=resume
    else step "${id}_full" python train_latent.py $LAT_BASE $(cat "$STUDY/args/$id.txt") $(length_flags $frac) --out_dir="$dir" --init_from=resume; fi
    done_ok "${id}_full" || return 1
    final_eval "$id" "$fam"
    [ -e "$dir/settled.json" ] && python -c "
import json, sys, predict_fid
d = sys.argv[1]; s = json.load(open(d + '/settled.json'))
g = predict_fid.history(d, 'val/guided_fid')
if g and s.get('pred_guided'):
    # like for like: the fit on the evals up to where the candidate stopped, evaluated at the extended run's last eval
    fl = predict_fid.floor_of(d); e, m = g[-1]
    pe = predict_fid.predict([x for x in g if x[0] <= s['epochs'] + 1e-6], e, fl)
    pf = predict_fid.predict(g, $CAP, fl)
    print(f\">>> prediction check {sys.argv[2]}: fit on <= {s['epochs']:.0f} epochs predicted {pe:.2f} at epoch {e:.0f}, measured {m:.2f} ({pe / m - 1:+.1%});\"
          f\" epoch-$CAP prediction {s['pred_guided']:.2f} then, {pf:.2f} from all {len(g)} evals\")
    json.dump({'stopped_at_epochs': s['epochs'], 'measured_epochs': e, 'measured': m, 'predicted_at_measured': pe,
               'predicted_target': s['pred_guided'], 'predicted_target_all_evals': pf}, open(d + '/prediction_check.json', 'w'))" "$dir" "$id"
    return 0
}
backfill_guided() { # id: a pixel run trained without the in-loop guided FID: score its kept checkpoints up to $CAND_MAX epochs the way
                   # the in-loop eval does (post-hoc EMA 0.10 at that step, 2K samples; the 6-scale search at the first checkpoint, then
                   # jit_common.cfg_track from the previous best) and write val/guided_fid / val/guided_cfg into its diagnostics
    local id=$1 dir it prev=""; dir=$(rdir "$id")
    for it in $(python -c "
import glob, re, sys
its = sorted(int(re.search(r'ckpt_(\d+)\.pt$', f).group(1)) for f in glob.glob(sys.argv[1] + '/ckpt_*.pt'))
print(' '.join(str(i) for i in its if i * 1024 / 1281167 <= $CAND_MAX + 1e-6))" "$dir"); do
        if python -c "import json, sys; sys.exit(0 if 'val/guided_fid' in json.load(open(sys.argv[1]))['scalars'] else 1)" "$dir/diagnostics/diag_$it.json"; then
            prev=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['scalars']['val/guided_cfg'])" "$dir/diagnostics/diag_$it.json"); continue
        fi
        local search; [ -z "$prev" ] && search="--cfg_search=6" || search="--cfg_track=$prev"
        eval_one "${id}_bg$it" "$id" pixel "$it" 0.10 2000 2000 "$dir/eval_backfill_$it" "$search"
        done_ok "${id}_bg$it" || return 1
        prev=$(python -c "
import json, glob, sys
r = json.load(open(glob.glob(sys.argv[1] + '/eval_*.json')[0])); c = min(r['fid'], key=r['fid'].get)
d = json.load(open(sys.argv[2])); d['scalars'].update({'val/guided_fid': r['fid'][c], 'val/guided_cfg': float(c), 'val/guided_backfilled': True})
json.dump(d, open(sys.argv[2], 'w')); print(float(c))" "$dir/eval_backfill_$it" "$dir/diagnostics/diag_$it.json")
    done
}
scale_lr() { python -c "print(f'{float(\"$1\") * float(\"$2\"):g}')"; } # lr factor
lr_of() { grep -o -- '--blr=[^ ]*' "$STUDY/args/$1.txt" | tail -1 | cut -d= -f2; }
LR_BUDGET=6 # candidates per learning-rate search (x2 until bracketed, then log bisection toward the better neighbour)
T_FULL=$(( CAP * 1251 )) # updates of a full run (every data size: the same number of updates)
wd_of() { python -c "s, lr = float('$1'), float('$2'); print(f'{s / (lr * $T_FULL):.3g}' if s else '0')"; } # decay strength s, lr -> weight decay
# weight decay as the averaging timescale tau = 1 / (lr wd) in units of a full run (s = 1 / tau): the quantity that transfers
# across widths and data sizes (AdamW timescale scaling: Wang & Aitchison; Bergsma et al.), so every run gets wd = s / (lr T)
lr_search() { # name family frac start budget prefix alias(value=id or -) fixed-args...: adaptive lr search; prints the winner id
    local name=$1 fam=$2 frac=$3 start=$4 budget=$5 prefix=$6 al=$7; shift 7
    local hs="--study=$STUDY --prefix=$prefix --start=$start --step=2 --budget=$budget --target_epochs=$CAP --max_epochs=$CAND_MAX"
    [ "$al" = - ] || hs="$hs --alias=$al"
    local k v
    while true; do # hp_search proposes a pending candidate (resumed) before a new one, and 'done' at its budget
        v=$(python hp_search.py next $hs) || return 1
        [ "$v" = done ] && break
        if [ "$al" != - ] && python -c "import sys; sys.exit(0 if abs(float('$v') - float('${al%%=*}')) < 1e-12 else 1)"; then
            backfill_guided "${al#*=}" >&2 || return 1 # the alias run (a finished full run at this value) is the candidate; its guided curve if missing
        else
            short "$prefix$v" "$fam" "$frac" "$(kill_at $(python hp_search.py ids $hs))" "$@" --blr=$v >&2
            cand_check "$prefix$v" || return 1
        fi
    done
    rank "$name" $(python hp_search.py ids $hs)
}
wd_search() { # name family frac lr baseline-id prefix fixed-args...: weight decay s in {0 (baseline), 1, then 4 or 0.25}; prints the winner id
    local name=$1 fam=$2 frac=$3 lr=$4 base=$5 prefix=$6; shift 6
    short "${prefix}1" "$fam" "$frac" "$(kill_at "$base")" "$@" --blr=$lr --weight_decay=$(wd_of 1 $lr) >&2
    cand_check "${prefix}1" || return 1
    local w1; w1=$(rank "${name}_1" "$base" "${prefix}1") || return 1
    local s2; s2=$([ "$w1" = "${prefix}1" ] && echo 4 || echo 0.25)
    short "${prefix}$s2" "$fam" "$frac" "$(kill_at "$base" "${prefix}1")" "$@" --blr=$lr --weight_decay=$(wd_of $s2 $lr) >&2
    cand_check "${prefix}$s2" || return 1
    rank "$name" "$base" "${prefix}1" "${prefix}$s2"
}
s_of() { case $1 in *_wd*) echo "${1##*_wd}" ;; *) echo 0 ;; esac; } # winner id -> its decay strength

# ---- 1. conditioning (D1) and pixel noise (D2) ---------------------------------------------------------------------------------
# the in-context runs conditioning.sh started (lr 1e-4; noise 1.0 is finished here if it is not), linked into the study
link_cond() { # study-id conditioning-step args: finish (if needed) and link a conditioning.sh run
    local id=$1 st=$2 args=$3 dir
    dir=$(grep -m1 '^run:  ' "runs/queue_logs/$st.log" 2>/dev/null | sed 's/^run:  //')
    [ -n "$dir" ] || { echo "=== $st: no run directory in runs/queue_logs/$st.log; stopping"; exit 1; }
    step "$st" python train_jit.py $PIX_BASE $args $(length_flags 1) --out_dir="$dir"
    need "$st"
    [ -e "$(rdir "$id")" ] || ln -s "$(cd "$dir" && pwd)" "$(rdir "$id")"
    echo "$args" > "$STUDY/args/$id.txt"
    final_eval "$id" pixel
}
link_cond cond_incontext cond_incontext_blr1e-4_noise1.0 "$(width_flags 192) --in_context_len=32 --blr=1e-4 --noise_scale=1.0 --aux_lr_mult=1.0"
link_cond cond_incontext_n05 cond_incontext_blr1e-4_noise0.5 "$(width_flags 192) --in_context_len=32 --blr=1e-4 --noise_scale=0.5 --aux_lr_mult=1.0"
train_gen cond_kvtable pixel $(width_flags 192) --kv_prefix_len=32 --kv_prefix_class_tokens=True --blr=1e-4 --noise_scale=1.0 --aux_lr_mult=1.0 $(length_flags 1)
for i in cond_incontext cond_incontext_n05 cond_kvtable; do final_done $i || { echo "=== $i: no final evaluation yet; stopping"; exit 1; }; done
if [ ! -e "$D/conditioning.txt" ]; then
    # D1 at matched training compute: the arm that used more compute, at its kept checkpoint nearest the other arm's final compute
    read -r long short_ kept <<< "$(python -c "
import json, glob, re, sys
st = sys.argv[1]
def info(i):
    d = f'{st}/runs/{i}'; r = json.load(open(d + '/config.json'))['resolved']
    per = r['fwd_gflops'] * 3 * r['effective_batch_size'] / 1e6
    its = sorted(int(re.search(r'ckpt_(\d+)\.pt$', f).group(1)) for f in glob.glob(d + '/ckpt_*.pt'))
    return per, its
pi, ii = info('cond_incontext'); pk, ik = info('cond_kvtable')
(l, pl, il), (s, ps, is_) = sorted([('cond_incontext', pi, ii), ('cond_kvtable', pk, ik)], key=lambda x: -x[1] * x[2][-1])
print(l, s, min(il, key=lambda i: abs(i * pl - ps * is_[-1])))" "$STUDY")"
    final_eval "$long" pixel "$kept" matched
    [ -e "$(rdir "$long")/matched_at.txt" ] || { echo "=== $long: matched-compute evaluation not finished; stopping"; exit 1; }
    fl=$(eval_fid "$(rdir "$long")/eval_matched"); fs=$(eval_fid "$(rdir "$short_")/eval_final")
    if python -c "import sys; sys.exit(0 if float('$fl') < 0.98 * float('$fs') else 1)"; then w=$long; else w=$short_; fi
    echo "${w#cond_}" > "$D/conditioning.txt"
    echo ">>> D1 conditioning at matched training compute: $long (update $kept) $fl vs $short_ (final) $fs -> ${w#cond_} (within 2%: the cheaper arm)"
fi
ARM=$(cat "$D/conditioning.txt")
if [ ! -e "$D/noise.txt" ]; then
    f1=$(eval_fid "$(rdir cond_incontext)/eval_final"); f05=$(eval_fid "$(rdir cond_incontext_n05)/eval_final")
    n=$(lt "$f05" "$f1" && echo 0.5 || echo 1.0); echo "$n" > "$D/noise.txt"
    echo ">>> D2 pixel noise scale (in-context, lr 1e-4, final guided FID-10K): 1.0 $f1 vs 0.5 $f05 -> $n"
fi
NOISE=$(cat "$D/noise.txt")
arm_flags() { case $1 in incontext) echo "--in_context_len=32" ;; kvtable) echo "--kv_prefix_len=32 --kv_prefix_class_tokens=True" ;;
                        ictable) echo "--in_context_len=32 --in_context_class_tokens=True" ;; esac; }

# ---- 1b. conditioning control (D1b): an in-context class table with the KV-prefix table's parameters --------------------------------
# The same learned 32-token x 1,001-class table as the KV prefix (identical parameter count), entering as JiT's in-context tokens at
# block 4 (residual stream) instead of as keys / values only, at the D1 setting, as a predict-and-stop candidate. Compared with the
# D1 winner at matched training compute: its predicted guided FID at the epoch where it has used the winner's 100-epoch compute vs
# the winner's measured in-loop guided FID at epoch 100 (in-context tokens cost more per image); it replaces the winner only if
# > 2% better there (else the cheaper winner stays). The equal-images comparison (its prediction at epoch 100) is reported too.
if [ "${RUN_IC_TABLE:-1}" = 1 ] && [ ! -e "$D/arm.txt" ]; then
    short cond_ictable pixel 1 0 $(width_flags 192) --in_context_len=32 --in_context_class_tokens=True --blr=1e-4 --noise_scale=1.0 --aux_lr_mult=1.0
    cand_check cond_ictable || exit 1
    read -r new_arm line <<< "$(python -c "
import json, sys, predict_fid
st, w = sys.argv[1], sys.argv[2]
cfg = lambda i: json.load(open(f'{st}/runs/{i}/config.json'))['resolved']
fi, fw = cfg('cond_ictable')['fwd_gflops'], cfg('cond_' + w)['fwd_gflops']
hw = predict_fid.history(f'{st}/runs/cond_' + w, 'val/guided_fid'); hi = predict_fid.history(f'{st}/runs/cond_ictable', 'val/guided_fid')
fl = predict_fid.floor_of(f'{st}/runs/cond_ictable')
if not hw:
    print(w, 'no in-loop guided curve for the D1 winner; control not compared'); sys.exit()
e_w, g_w = hw[-1] # the winner at its end (epoch 100)
e_match = e_w * fw / fi # where the in-context table has used the same training compute
p_match, p_eq = predict_fid.predict(hi, e_match, fl), predict_fid.predict(hi, e_w, fl)
arm = 'ictable' if p_match is not None and p_match < 0.98 * g_w else w
print(arm, f'D1 winner ({w}) guided FID-2K {g_w:.2f} at epoch {e_w:.0f}; in-context table predicted {p_match:.2f} at matched compute (epoch {e_match:.0f}), {p_eq:.2f} at equal images (epoch {e_w:.0f}); stopped at epoch {hi[-1][0]:.0f}')
" "$STUDY" "$(cat "$D/conditioning.txt")")"
    echo "$new_arm" > "$D/arm.txt"; echo "$line" > "$D/ictable_control.txt"
    echo ">>> D1b conditioning control: $line -> $new_arm"
fi
ARM=$(cat "$D/arm.txt" 2>/dev/null || cat "$D/conditioning.txt")
COND=$(arm_flags "$ARM")
echo "=== conditioning: $ARM; pixel noise scale $NOISE"

# ---- 2. pixel lr (D3) and weight decay (D4), W192, full data ------------------------------------------------------------------------
# start: JiT's AdamW lr at batch 1024 (2e-4; Muon match_rms keeps the AdamW lr). The finished conditioning run is the 1e-4
# candidate when it has the same setting (same arm, noise, no decay)
AL=-; [ "$ARM" = kvtable ] && [ "$NOISE" = 1.0 ] && AL=1e-4=cond_kvtable
[ "$ARM" = ictable ] && [ "$NOISE" = 1.0 ] && AL=1e-4=cond_ictable
PIXP=$([ "$ARM" = kvtable ] && echo tune_pix_lr || echo "tune_pix_${ARM}_lr") # candidate ids per arm (no clash if the arm changes)
[ "$ARM" = incontext ] && [ "$NOISE" = 1.0 ] && AL=1e-4=cond_incontext
[ "$ARM" = incontext ] && [ "$NOISE" = 0.5 ] && AL=1e-4=cond_incontext_n05
# (conditioning.sh's in-context runs predate the in-loop guided FID: lr_search rebuilds an alias run's guided curve from its kept
#  checkpoints when the search proposes its value)
LW1=$(lr_search pixel_lr pixel 1 2e-4 $LR_BUDGET $PIXP $AL $(width_flags 192) $COND --noise_scale=$NOISE) || exit 1
PIX_LR=$(lr_of "$LW1")
PW=$(wd_search pixel_wd pixel 1 $PIX_LR "$LW1" tune_pix_wd $(width_flags 192) $COND --noise_scale=$NOISE) || exit 1
PIX_S=$(s_of "$PW")
[ -e "$STUDY/runs/$PW/settled.json" ] && { extend "$PW" pixel 1 pixel_wd || exit 1; }
echo "=== pixel (W192): lr $PIX_LR, weight decay s $PIX_S (wd $(wd_of $PIX_S $PIX_LR)); cell $PW"

# ---- 3. pixel S: bottleneck (D5), then the lr's width transfer (D6) -----------------------------------------------------------------
PS="$COND --noise_scale=$NOISE"
short tune_pixS_bn128 pixel 1 0 $(width_flags 384) --bottleneck_dim=128 --mup_base_bottleneck=128 $PS --blr=$PIX_LR --weight_decay=$(wd_of $PIX_S $PIX_LR)
cand_check tune_pixS_bn128 || exit 1
short tune_pixS_bn64 pixel 1 "$(kill_at tune_pixS_bn128)" $(width_flags 384) --bottleneck_dim=64 --mup_base_bottleneck=32 $PS --blr=$PIX_LR --weight_decay=$(wd_of $PIX_S $PIX_LR)
cand_check tune_pixS_bn64 || exit 1
BW=$(rank pixel_S_bottleneck tune_pixS_bn64 tune_pixS_bn128) || exit 1
BN_RULE=$([ "$BW" = tune_pixS_bn64 ] && echo proportional || echo fixed)
bn_of() { if [ "$BN_RULE" = proportional ]; then echo $(( ($1 + 3) / 6 )); else echo 128; fi; } # width / 6, rounded
gen_width() { if [ "$1" = pixel ]; then echo "$(width_flags $2) --bottleneck_dim=$(bn_of $2) --mup_base_bottleneck=$(bn_of 192)"; else width_flags $2; fi; }
echo "=== pixel bottleneck rule: $BN_RULE (W192 $(bn_of 192), W256 $(bn_of 256), S $(bn_of 384), B $(bn_of 768))"
NB=$(python -c "import json; r = json.load(open('$D/pixel_lr.json'))['rows']; print(r[1]['id'])") # the W192 search's runner-up lr
NLR=$(lr_of "$NB")
short tune_pixS_lr$NLR pixel 1 "$(kill_at "$BW")" $(gen_width pixel 384) $PS --blr=$NLR --weight_decay=$(wd_of $PIX_S $NLR)
cand_check tune_pixS_lr$NLR || exit 1
SW=$(rank pixel_S_lr "$BW" tune_pixS_lr$NLR) || exit 1
extend "$SW" pixel 1 pixel_S_lr || exit 1
S_LR=$(lr_of "$SW")
echo "=== pixel lr at S (muP-transferred from W192): $S_LR (W192: $PIX_LR; $([ "$S_LR" = "$PIX_LR" ] && echo "transfer holds" || echo "transfer off by $S_LR / $PIX_LR")); used for W256, S and B"

# ---- 4. tokenizer lr (D7): tuned at DiTo-$TOK_TUNE_SIZE, used at every tokenizer size ---------------------------------------------
TOK_V=v2 # tokenizer version in run names: v2 = the paper's encoder at every size + post-hoc EMA (v1: DiTo-S halved the encoder, no EMA)
tok_id() { echo "tok_$1${TOK_V}_frac$2_lr$3"; } # size, data fraction, lr
TOK_EVAL="--eval_every=$TOK_EVERY --eval_images=2000"
TOK_SETTLE="--settle_tol=0.02 --settle_target_updates=$TOK_TARGET --settle_min_updates=$TOK_MIN --settle_max_updates=$TOK_MAX"
tok_kill() { # tokenizer candidate dirs: KILL x the best finished candidate's predicted rFID at TOK_TARGET (0 when none yet)
    python -c "
import json, os, sys
p = [json.load(open(f)).get('pred_rfid') for f in (os.path.join(d, 'settled.json') for d in sys.argv[2:]) if os.path.exists(f)]
p = [v for v in p if v is not None]
print(min(p) * float(sys.argv[1]) if p else 0)" "$KILL" "$@"
}
latents() { # tokenizer checkpoint: encode the dataset (both flips) and its rFID
    local ck=$1 tag; tag=$(echo "$ck" | sed 's|.*/runs/||; s|/ckpt_|_|; s|\.pt$||; s|/|_|g')
    [ -e "$ck" ] || { echo "=== tokenizer checkpoint $ck does not exist: stopping"; exit 1; }
    step "lat_$tag" python prepare_latents.py --data_dir=$DATA --vae=dito:$ck
    step "rfid_$tag" python latent_rfid.py --data_dir=$DATA --vae=dito:$ck
    step "rfid2k_$tag" python latent_rfid.py --data_dir=$DATA --vae=dito:$ck --num_images=2000 # the latent runs' prediction floor
}
tok_ckpts() { ls "$(rdir "$(tok_id $1 $2 $TOK_LR)")"/ckpt_*.pt 2>/dev/null | sed 's/.*ckpt_\([0-9]*\)\.pt/\1/' | sort -n; } # size frac: kept updates
tok_last() { echo "$(rdir "$(tok_id $1 $2 $TOK_LR)")/ckpt_$(tok_ckpts $1 $2 | tail -1).pt"; }
tok_train() { # size frac: the study's tokenizer of this size on this data size (its own subset) at the tuned lr, trained until its
              # predicted rFID settles (TOK_MIN-TOK_MAX updates); its last checkpoint encoded. (DiTo-$TOK_TUNE_SIZE on full data: D7's winner)
    local id; id=$(tok_id $1 $2 $TOK_LR)
    step "$id" python train_dito.py --data_dir=$DATA --size=$1 --lr=$TOK_LR --max_updates=$TOK_MAX $TOK_EVAL $TOK_SETTLE \
        $( [ "$2" = 1 ] || echo "--train_frac=$2" ) --out_dir="$(rdir "$id")" $( [ -e "$(rdir "$id")/ckpt.pt" ] && echo --init_from=resume )
    [ -e "$(rdir "$id")/settled.json" ] || { echo "=== tokenizer $id has not finished; stopping"; exit 1; }
    latents "$(tok_last $1 $2)"
}
# candidates: from the paper's lr (1e-4 at the paper's batch 64; Muon match_rms keeps the AdamW lr), adaptive, up to LR_BUDGET (as the generators), ranked on predicted
# rFID at TOK_TARGET; each trains until its prediction settles, and is stopped early once clearly worse than the best so far (KILL)
TS="--study=$STUDY --prefix=tok_${TOK_TUNE_SIZE}${TOK_V}_frac1_lr --start=1e-4 --step=2 --budget=$LR_BUDGET --score=rfid" # the generators' budget
while true; do # a pending candidate (interrupted) is resumed before a new one is proposed
    lr=$(python hp_search.py next $TS) || exit 1
    [ "$lr" = done ] && break
    tid=$(tok_id $TOK_TUNE_SIZE 1 $lr)
    tk=$(tok_kill $(for v in $(python hp_search.py ids $TS); do [ "$v" = "$tid" ] || echo "$(rdir "$v")"; done))
    step "$tid" python train_dito.py --data_dir=$DATA --size=$TOK_TUNE_SIZE --lr=$lr --max_updates=$TOK_MAX $TOK_EVAL $TOK_SETTLE \
        $(python -c "import sys; sys.exit(0 if float('$tk') > 0 else 1)" && echo "--settle_kill=$tk") --out_dir="$(rdir "$tid")" \
        $( [ -e "$(rdir "$tid")/ckpt.pt" ] && echo --init_from=resume )
    cand_check "$tid" || exit 1
done
python -c "
import json, os, sys
rows = [(json.load(open(os.path.join(sys.argv[2], i, 'settled.json'))).get('pred_rfid'), i) for i in sys.argv[3:]]
rows = sorted((v, i) for v, i in rows if v is not None)
print('tok_lr: predicted rFID-2K at $TOK_TARGET updates: ' + ', '.join(f'{i} {v:.2f}' for v, i in rows))
open(sys.argv[1], 'w').write(f'{rows[0][1]} {rows[0][0]}\n')" "$D/tok_lr.txt" "$STUDY/runs" $(python hp_search.py ids $TS) || exit 1
TW=$(cut -d' ' -f1 "$D/tok_lr.txt"); TOK_LR=${TW##*_lr}
tok_train $TOK_TUNE_SIZE 1 # the winner is the full-data DiTo-$TOK_TUNE_SIZE (already trained): its last checkpoint encoded
echo "=== tokenizer lr: $TOK_LR (tuned at DiTo-$TOK_TUNE_SIZE; used at $TOK_SIZES)"

# ---- 5. latent lr (D8) and weight decay (D9), W192, full data, on DiTo-$TOK_TUNE_SIZE (tune small) ------------------------------------
# start: SiT / the DiTo authors' AdamW 1e-4 at batch 256, sqrt batch scaling to 1024 = 2e-4 (Muon match_rms keeps the AdamW lr)
LL1=$(lr_search latent_lr latent 1 2e-4 $LR_BUDGET tune_lat_lr - $(width_flags 192) $COND --vae=dito:$(tok_last $TOK_TUNE_SIZE 1)) || exit 1
LAT_LR=$(lr_of "$LL1")
LW=$(wd_search latent_wd latent 1 $LAT_LR "$LL1" tune_lat_wd $(width_flags 192) $COND --vae=dito:$(tok_last $TOK_TUNE_SIZE 1)) || exit 1
LAT_S=$(s_of "$LW")
extend "$LW" latent 1 latent_wd || exit 1
echo "=== latent (W192): lr $LAT_LR, weight decay s $LAT_S (wd $(wd_of $LAT_S $LAT_LR))"
recipe() { # family frac width -> its recipe: the tuned lr (pixel: S's at width >= 256), times the N/8 factor at N/8; wd from the decay timescale
    local lr; if [ "$1" = pixel ]; then lr=$([ "$3" -ge 256 ] && echo "$S_LR" || echo "$PIX_LR"); else lr=$LAT_LR; fi
    [ "$2" = 0.125 ] && lr=$(scale_lr $lr "$(cat "$D/$1_lr_factor_frac0.125.txt")")
    local s; s=$([ "$1" = pixel ] && echo "$PIX_S" || echo "$LAT_S")
    if [ "$1" = pixel ]; then echo "$PS --blr=$lr --weight_decay=$(wd_of $s $lr)"; else echo "$COND --blr=$lr --weight_decay=$(wd_of $s $lr)"; fi
}

# ---- matrix machinery: predict-and-stop cells, extended only where the pixel-vs-latent decision could depend on them ------------
GRID_SETTLE="--settle_tol=0.02 --settle_patience=2 --settle_min_epochs=20 --settle_max_epochs=$CAP"
grid_cell() { # id family frac args...: train until the predicted converged guided FID settles (or the full length); final evaluation
    local id=$1 fam=$2 frac=$3; shift 3
    final_done "$id" && return 0
    echo "$*" > "$STUDY/args/$id.txt"; echo "$fam" > "$STUDY/args/$id.fam"
    if [ "$fam" = pixel ]; then step "$id" python train_jit.py $PIX_BASE "$@" $(length_flags $frac) $GRID_SETTLE --out_dir="$(rdir "$id")"
    else step "$id" python train_latent.py $LAT_BASE "$@" $(length_flags $frac) $GRID_SETTLE --out_dir="$(rdir "$id")"; fi
    done_ok "$id" || return 1
    final_eval "$id" "$fam"
}
extend_cell() { # id frac: resume a matrix run to the full length (no stopping rule), then its final evaluation at the new end
    local id=$1 frac=$2 fam; fam=$(cat "$STUDY/args/$id.fam" 2>/dev/null || echo pixel); local dir; dir=$(rdir "$id")
    if [ "$fam" = pixel ]; then step "${id}_ext" python train_jit.py $PIX_BASE $(cat "$STUDY/args/$id.txt") $(length_flags $frac) --out_dir="$dir" --init_from=resume
    else step "${id}_ext" python train_latent.py $LAT_BASE $(cat "$STUDY/args/$id.txt") $(length_flags $frac) --out_dir="$dir" --init_from=resume; fi
    done_ok "${id}_ext" && final_eval "$id" "$fam"
}
matrix() { # frac: the cells of one data size, then up to 3 extension passes (extend_plan.py), then the manifest
    local f=$1 ws; ws=$([ "$f" = 1 ] && echo "192 256 384" || echo "192 384")
    local ids="" w sys_ fam tok extra id sizes; sizes=$([ "$f" = 1 ] && echo "$TOK_SIZES" || echo "$TOK_TUNE_SIZE") # smaller data: DiTo-$TOK_TUNE_SIZE
    for w in $ws; do
        for sys_ in pixel $sizes; do # pixel, then a latent cell per tokenizer size (its study tokenizer's last checkpoint)
            if [ $sys_ = pixel ]; then fam=pixel; tok=-; extra=""
            else fam=latent; tok=$(tok_last $sys_ $f); extra="--vae=dito:$tok"; fi
            id=m_${sys_}_w${w}_frac$f
            # the tuning winners are these cells (same family, width, data, recipe, tokenizer): reused, not retrained
            [ $w = 192 ] && [ $sys_ = pixel ] && [ $f = 1 ] && id=$PW
            [ $w = 384 ] && [ $sys_ = pixel ] && [ $f = 1 ] && id=$SW
            [ $w = 192 ] && [ $sys_ = $TOK_TUNE_SIZE ] && [ $f = 1 ] && id=$LW
            [ $w = 192 ] && [ $sys_ = pixel ] && [ $f = 0.125 ] && id=$(cut -d' ' -f1 "$D/pixel_lr_frac0.125.txt")
            [ $w = 192 ] && [ $sys_ = $TOK_TUNE_SIZE ] && [ $f = 0.125 ] && id=$(cut -d' ' -f1 "$D/latent_lr_frac0.125.txt")
            [ -e "$STUDY/args/$id.fam" ] || echo "$fam" > "$STUDY/args/$id.fam"
            if ! final_done "$id"; then grid_cell $id $fam $f $(gen_width $fam $w) $(recipe $fam $f $w) $extra || return 1; fi
            ids="$ids $id"
            echo "$id $fam $w $tok $sys_" >> "$D/.cells_frac$f.tmp"
        done
    done
    local pass ext
    for pass in 1 2 3; do
        ext=$(python extend_plan.py --study=$STUDY --frac=$f --full_epochs=$CAP --margin=${EXT_MARGIN:-0.10} $ids) || return 1
        [ -z "$ext" ] && break
        echo ">>> matrix data $f, extension pass $pass: $ext"
        for id in $ext; do extend_cell $id $f || return 1; done
    done
    sort -u "$D/.cells_frac$f.tmp" | while read -r id fam w tok sys_; do
        final_done "$id" && manifest "$id" $fam $w $f "$tok"
    done
    rm -f "$D/.cells_frac$f.tmp"
}

# ---- 5c. the tokenizer axis and the rFID -> generation link ----------------------------------------------------------------------------
# Every size in TOK_SIZES at the tuned lr (DiTo-$TOK_TUNE_SIZE is D7's winner); their rFID curves (in-loop, every TOK_EVERY updates) fit
# the tokenizer law r(size, updates) in frontier.py. Link runs (W192 latent, the tuned recipe, predict-and-stop) fit how generation
# follows rFID (the frontier's latent model F = E + c r + ...), chosen sequentially (link_plan.py): the free end points first, each
# size's last checkpoint at W192 (DiTo-$TOK_TUNE_SIZE: the tuned latent run; the others: their W192 grid cells, run here early), then
# one checkpoint in the widest rFID gap; another only if the line through the rest misses it by more than LINK_TOL (5%), at most
# LINK_MAX (2) intermediate runs.
for z in $TOK_SIZES; do tok_train $z 1; done
LINK_ENDS=$LW
for z in $TOK_SIZES; do
    [ $z = $TOK_TUNE_SIZE ] && continue
    id=m_${z}_w192_frac1 # the matrix's cell (same id, family, width, recipe, tokenizer): reused there
    echo latent > "$STUDY/args/$id.fam"
    final_done "$id" || grid_cell $id latent 1 $(gen_width latent 192) $(recipe latent 1 192) --vae=dito:$(tok_last $z 1) || exit 1
    LINK_ENDS="$LINK_ENDS,$id"
done
TOK_DIRS=$(for z in $TOK_SIZES; do echo -n "$(rdir "$(tok_id $z 1 $TOK_LR)"),"; done)
touch "$D/link_probes.txt"
while true; do
    ck=$(python link_plan.py next --study=$STUDY --cap=$CAP --tokenizers="$TOK_DIRS" --ends="$LINK_ENDS" \
         --probes="$(paste -sd, "$D/link_probes.txt")" --tol=${LINK_TOL:-0.05} --max=${LINK_MAX:-2}) || exit 1
    [ "$ck" = done ] && break
    id=p_$(basename "$(dirname "$ck")")_$(basename "$ck" .pt | sed 's/ckpt_//')
    grep -qx "$id" "$D/link_probes.txt" || echo "$id" >> "$D/link_probes.txt" # (listed before it runs: a restart resumes it)
    mkdir -p "$(rdir "$id")"; echo "{\"ckpt\": \"$ck\"}" > "$(rdir "$id")/proposal.json"
    latents "$ck"
    echo latent > "$STUDY/args/$id.fam"
    final_done "$id" || grid_cell $id latent 1 $(gen_width latent 192) $(recipe latent 1 192) --vae=dito:$ck || exit 1
done
# cheap end: is DiTo-$TOK_TUNE_SIZE more converged than this FID scale needs? Bisection over its kept checkpoints below the last for the
# cheapest whose W192 latent run stays within LINK_CHEAP_TOL (3%) of the tuned run on its last checkpoint (predicted converged guided
# FID, same epoch horizon); at most LINK_CHEAP_MAX (3) runs. They are link runs too: the frontier's rFID term is then fitted over the
# wider range, and its allocation can choose an earlier, cheaper tokenizer where that pays.
touch "$D/link_cheap.txt"
while true; do
    ck=$(python link_plan.py cheap --study=$STUDY --cap=$CAP --tokenizer="$(rdir "$(tok_id $TOK_TUNE_SIZE 1 $TOK_LR)")" --base=$LW \
         --probes="$(paste -sd, "$D/link_cheap.txt")" --tol=${LINK_CHEAP_TOL:-0.03} --max=${LINK_CHEAP_MAX:-3}) || exit 1
    [ "$ck" = done ] && break
    id=p_$(basename "$(dirname "$ck")")_$(basename "$ck" .pt | sed 's/ckpt_//')
    grep -qx "$id" "$D/link_cheap.txt" || echo "$id" >> "$D/link_cheap.txt"
    mkdir -p "$(rdir "$id")"; echo "{\"ckpt\": \"$ck\"}" > "$(rdir "$id")/proposal.json"
    latents "$ck"
    echo latent > "$STUDY/args/$id.fam"
    final_done "$id" || grid_cell $id latent 1 $(gen_width latent 192) $(recipe latent 1 192) --vae=dito:$ck || exit 1
done
for id in $(echo "$LINK_ENDS" | tr ',' ' ') $(cat "$D/link_probes.txt") $(cat "$D/link_cheap.txt"); do # into the frontier's manifest
    final_done "$id" && manifest "$id" latent 192 1 "$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['resolved']['vae'].replace('dito:', ''))" "$(rdir "$id")/config.json")"
done

# ---- 5d. anchor: are DiTo latents a fair latent space? (D9b) ------------------------------------------------------------------------
# The same W192 latent generator (the tuned recipe) on an established tokenizer, MAR's KL-16 (ImageNet-1k only, f16 c16; patch 1 ->
# 64 tokens, as DiTo f8 with patch 2 and pixel /16). Compared at equal reconstruction quality, not equal size: the probes'
# predicted converged guided FID-2K against their tokenizers' rFID-2K (a line, F = a + c r), read at KL-16's rFID-2K, vs the KL-16
# run's own prediction. More than ANCHOR_RATIO (1.10) worse there: DiTo latents are harder to model than their reconstruction quality
# implies, and a pixel win would partly be that artifact: the study stops (ACCEPT_ANCHOR=1 continues). Gated only when KL-16's rFID lies
# within (or at most 20% below) the DiTo link range; farther out the line is an extrapolation, and the comparison is reported only.
# Off by default (user, 2026-12-04: DiTo is doing well enough; MAR set aside, re-introduced if required): RUN_ANCHOR=1 runs it.
if [ "${RUN_ANCHOR:-0}" = 1 ]; then # (body not indented: it holds a python -c program)
[ -e "$DATA/latents_mar-kl16/meta.json" ] || step anchor_latents python prepare_latents.py --data_dir=$DATA --vae=mar-kl16
step anchor_rfid2k python latent_rfid.py --data_dir=$DATA --vae=mar-kl16 --num_images=2000 # its rFID-2K and prediction floor
short anchor_mar_kl16 latent 1 0 $(width_flags 192) $(recipe latent 1 192) --vae=mar-kl16 --patch_size=1
cand_check anchor_mar_kl16 || exit 1
python -c "
import json, os, sys
import numpy as np, predict_fid
study, cap, lim = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
def at(i): # (rFID-2K of the run's tokenizer, predicted converged guided FID-2K)
    d = os.path.join(study, 'runs', i); res = json.load(open(os.path.join(d, 'config.json')))['resolved']
    r = json.load(open(os.path.join(res['latent_dir'], 'rfid_2k.json')))['rfid']
    return r, predict_fid.predict(predict_fid.history(d, 'val/guided_fid'), cap, predict_fid.floor_of(d))
pr = [at(i) for i in sys.argv[4:]]
ra, fa = at('anchor_mar_kl16')
c, a = np.polyfit([r for r, _ in pr], [f for _, f in pr], 1) if len(pr) >= 2 else (0.0, pr[0][1])
fd = a + c * ra
print('>>> anchor (W192 latent, predicted converged guided FID-2K vs tokenizer rFID-2K): DiTo probes ' + ', '.join(f'rFID {r:.1f} -> {f:.2f}' for r, f in sorted(pr))
      + f'; the DiTo line at KL-16\'s rFID {ra:.1f}: {fd:.2f}; MAR KL-16 measured {fa:.2f} (ratio {fd / fa:.3f}; limit {lim})')
inside = ra >= 0.8 * min(r for r, _ in pr) # the line is read within (or just below) the DiTo range: a decision; farther out, a report
json.dump({'probes': pr, 'line': [float(a), float(c)], 'kl16': [ra, fa], 'ratio': fd / fa, 'gated': inside}, open(os.path.join(study, 'decisions', 'anchor.json'), 'w'))
if not inside:
    print(f'    KL-16\'s rFID {ra:.1f} lies below the DiTo link range ({min(r for r, _ in pr):.1f}-{max(r for r, _ in pr):.1f}): the line is extrapolated, so this is reported, not gated')
sys.exit(0 if (fd / fa <= lim or not inside) else 1)" "$STUDY" "$CAP" "${ANCHOR_RATIO:-1.10}" $(echo "$LINK_ENDS" | tr ',' ' ') $(cat "$D/link_probes.txt") \
    || [ "${ACCEPT_ANCHOR:-0}" = 1 ] \
    || { echo "=== at equal reconstruction quality the DiTo latents generate worse than KL-16's: a pixel win could partly be a latent-space"
         echo "    artifact. Revisit the tokenizer, or ACCEPT_ANCHOR=1 to continue (the gap is then reported with the frontier)"; exit 1; }
fi

# ---- 6. the full-data study: matrix, frontier, frozen B forecasts, B (the hypothesis at full data, as early as possible) --------------
matrix 1 || exit 1
step study_frontier_full python frontier.py --study=$STUDY
if [ ! -e "$STUDY/predictions_w768.json" ]; then
    python frontier.py --study=$STUDY --predict_width=768 || exit 1
    echo ">>> B forecasts frozen: $STUDY/predictions_w768.json ($(cat "$STUDY/predictions_w768.json.sha256"))"
fi
sha256sum -c <(echo "$(cat "$STUDY/predictions_w768.json.sha256")  $STUDY/predictions_w768.json") >/dev/null 2>&1 \
    || { echo "=== predictions_w768.json changed after freezing: stopping"; exit 1; }
# matched-compute FID-10K check, pixel B vs pixel S (before pixel B finishes): pixel B's in-loop guided FID-2K flattened at ~26.6 from
# epoch 20 while its unguided FID and held-out loss kept improving well past S's. The final-eval protocol (6-scale CFG search from 3,
# best post-hoc EMA, fresh 10K samples) on kept checkpoints at equal training compute (B ~45.6 PF / epoch, S ~11.7): B epoch 10 vs
# S 40, 20 vs 80, 25 vs 100 (S's final). Tells whether the 2K guided ceiling is the metric or the models.
if [ -e "$(rdir b_pixel)/ckpt_31275.pt" ]; then
    for pair in 10:40 20:80 25:100; do
        be=${pair%%:*}; se=${pair##*:}
        final_eval b_pixel pixel $(( be / 5 * 6255 )) chk$be || exit 1
        [ "$se" = 100 ] || { final_eval $SW pixel $(( se / 5 * 6255 )) chk$se || exit 1; }
    done
    [ -e "$D/b_vs_s_10k.txt" ] || python -c "
import sys
print('>>> matched-compute FID-10K, pixel B vs pixel S (final-eval protocol):')
rows = [l.split() for l in sys.stdin if l.strip()]
for be, fb, se, fs in rows:
    print(f'    B epoch {be:>3} ({float(be) * 45.6:5.0f} PF): {float(fb):6.2f}   |   S epoch {se:>3} ({float(se) * 11.72:5.0f} PF): {float(fs):6.2f}   ({float(fb) / float(fs) - 1:+.1%})')
" <<< "$(for pair in 10:40 20:80 25:100; do be=${pair%%:*}; se=${pair##*:}
          echo "$be $(eval_fid "$(rdir b_pixel)/eval_chk$be") $se $(eval_fid "$(rdir $SW)/eval_$([ "$se" = 100 ] && echo final || echo chk$se)")"; done)" \
        | tee "$D/b_vs_s_10k.txt"
else
    echo "=== matched-compute check: pixel B has no epoch-25 checkpoint yet; it runs at the next restart once B has one"
fi

# evaluation-protocol diagnostics (before pixel B resumes): both pixel models plateau at ~13 FID-10K guided, while pixel B's unguided
# FID and held-out loss keep improving. Suspects, all at evaluation time: the CFG scale chosen on 2K samples (B 9, S 5.8; JiT ~3), the
# post-hoc EMA (both finals chose 0.02, the shortest tracked), 50 sampler steps. For pixel B (its epoch-35 stop) and pixel S (epoch 100),
# fresh 10K samples (seed 1): CFG 3 / 4 / 6 / 9 at EMA 0.02; then at the best of those, EMA 0.01 and the raw weights; 100 Heun steps.
diag_eval() { # id ckpt-iter: the diagnostic set for one checkpoint -> {run}/eval_diag_*
    local id=$1 it=$2 dir; dir=$(rdir "$1")
    eval_one "diag_${id}_cfg" "$id" pixel "$it" 0.02 10000 10000 "$dir/eval_diag_cfg" "--cfgs=3.0,4.0,6.0,9.0 --seed=1 --plot=False" || return 1
    local c; c=$(python -c "
import glob, json, sys
r = json.load(open(glob.glob(sys.argv[1] + '/eval_*.json')[0])); f = r.get('final') or {}
fid = {k: (v['fid'] if isinstance(v, dict) else v) for k, v in f.items() if isinstance(v, dict) and 'fid' in v} or r['fid']
print(min(fid, key=lambda k: fid[k]))" "$dir/eval_diag_cfg") || return 1
    eval_one "diag_${id}_ema0.01" "$id" pixel "$it" 0.01 10000 10000 "$dir/eval_diag_ema0.01" "--cfgs=$c --seed=1"
    eval_one "diag_${id}_raw" "$id" pixel "$it" 0 10000 10000 "$dir/eval_diag_raw" "--cfgs=$c --seed=1 --ema=0"
    eval_one "diag_${id}_steps100" "$id" pixel "$it" 0.02 10000 10000 "$dir/eval_diag_steps100" "--cfgs=$c --seed=1 --num_sampling_steps=100"
}
if [ -e "$(rdir b_pixel)/ckpt_43785.pt" ]; then
    diag_eval b_pixel 43785 || exit 1
    diag_eval $SW 125100 || exit 1
    [ -e "$D/pixel_eval_diag.txt" ] || python -c "
import glob, json, os, sys
def fids(d):
    fs = glob.glob(d + '/eval_*.json')
    if not fs: return {}
    r = json.load(open(fs[0])); f = r.get('final') or {}
    return {k: v['fid'] for k, v in f.items() if isinstance(v, dict) and 'fid' in v} or r['fid']
print('>>> pixel evaluation diagnostics (FID-10K, fresh samples, seed 1):')
for name, run in (('pixel B, epoch 35', sys.argv[1]), ('pixel S, epoch 100', sys.argv[2])):
    cfg = fids(run + '/eval_diag_cfg')
    print(f'  {name}: CFG ' + ', '.join(f'{k}: {float(v):.2f}' for k, v in sorted(cfg.items(), key=lambda t: float(t[0]))) + ' (EMA 0.02)')
    for tag, lab in (('ema0.01', 'EMA 0.01'), ('raw', 'raw weights'), ('steps100', '100 Heun steps')):
        v = fids(run + '/eval_diag_' + tag)
        print(f'      at the best CFG, {lab}: ' + ', '.join(f'{float(x):.2f}' for x in v.values()))
" "$(rdir b_pixel)" "$(rdir $SW)" | tee "$D/pixel_eval_diag.txt"
fi

# lr-decay branches where frontier.py's decay model has no measurement (user, 2026-12-16: continue, add the decay to past runs as needed):
# the pixel widths below S (its pairs span S..B, so W192 / W256 borrow S's gain). Latent cells lie inside the measured latent pairs.
for r_ in $PW m_pixel_w256_frac1; do # the W192 pixel run (the weight-decay winner, tune_pix_wd4) and the W256 cell
    [ -d "$(rdir "$r_")" ] && { decay_end "$r_" pixel || true; }
done
# top-ups for queues/decay_branches.sh's matched pairs whose best sat at the top of their CFG grid (4 / 6 pixel, 6 / 9 latent), and latent
# W192 at its own final EMA (0.05): each side takes its best over every evaluation (frontier.py best10k)
topup() { # step-name family src-id step sigma cfgs out-dir: one more FID-10K evaluation of a kept step (fresh samples, seed 1)
    local name=$1 fam=$2 src=$3 it=$4 sig=$5 cf=$6 out=$7
    if [ "$fam" = pixel ]; then
        step "$name" python eval_jit.py --ckpt="$(rdir "$src")/ckpt_$it.pt" --data_dir=$DATA --phema_std=$sig --sweep_num_images=10000 \
            --final_num_images=10000 --out_dir="$out" $GUIDE_INTERVAL --cfgs=$cf --seed=1 --plot=False
    else
        step "$name" python train_latent.py $LAT_BASE $(cat "$STUDY/args/$src.txt") --out_dir="$(rdir "$src")" --init_from=resume --eval_phema=$sig \
            --eval_at=$it --fid_num_images=10000 --eval_final_images=0 --eval_out_dir="$out" --eval_cfgs=$cf --seed=1
    fi
}
topup topup_b_pixel_e35_const pixel b_pixel 43785 0.02 9.0 "$(rdir b_pixel)/eval_const10k_e35_s0.02" || true
topup topup_pixS_e60_const pixel tune_pixS_bn128 75060 0.02 9.0 "$(rdir tune_pixS_bn128)/eval_const10k_e60_s0.02" || true
topup topup_pixS_e60_dec pixel br_tune_pixS_bn128_e50 75060 0.02 9.0 "$(rdir br_tune_pixS_bn128_e50)/eval_dec10k_s0.02" || true
topup topup_latW192_e60_const latent tune_lat_lr0.00113 75060 0.05 6.0,9.0,13.5 "$(rdir tune_lat_lr0.00113)/eval_const10k_e60_s0.05" || true
[ -e "$STUDY/args/br_tune_lat_lr0.00113_e50.txt" ] || cp "$STUDY/args/tune_lat_lr0.00113.txt" "$STUDY/args/br_tune_lat_lr0.00113_e50.txt"
topup topup_latW192_e60_dec latent br_tune_lat_lr0.00113_e50 75060 0.05 6.0,9.0,13.5 "$(rdir br_tune_lat_lr0.00113_e50)/eval_dec10k_s0.05" || true

# pixel B guidance diagnostic (2026-12-17): the decayed model at epoch 110 equals the decayed one at 65 in guided FID-10K (10.20 vs
# 10.11) although its unguided FID (36 vs 40), IS and precision at matched CFG all improved; recall at the best FID sits at ~0.55 in
# both. Does guidance in the high-noise part of the trajectory cap diversity (Kynkaanniemi et al. 2024)? Both decayed models, FID-10K
# (EMA 0.02, fresh samples, seed 1) with guidance off for t < 0.1 (the study's), 0.25 and 0.4, and lower scales for 0.1
for m_ in br_b_pixel_e55:81315 br_b_pixel_e100:137610; do
    r_=${m_%%:*}; i_=${m_##*:}
    for v_ in 0.1:2.0,2.5 0.25:3.0,4.0,5.5 0.4:4.0,6.0,8.0; do
        lo_=${v_%%:*}; cf_=${v_##*:}
        step "gdiag_${r_}_lo$lo_" python eval_jit.py --ckpt="$(rdir $r_)/ckpt_$i_.pt" --data_dir=$DATA --phema_std=0.02 --sweep_num_images=10000 \
            --final_num_images=10000 --out_dir="$(rdir $r_)/eval_gdiag_lo$lo_" --interval_min=$lo_ --interval_max=1.0 --cfgs=$cf_ --seed=1 --plot=False || true
    done
done

# latent B on a tokenizer larger than DiTo-$TOK_TUNE_SIZE only if that tokenizer pays off at the largest grid width (S): its S-width latent
# cell's predicted converged guided FID beats DiTo-$TOK_TUNE_SIZE's by more than B_TOK_GAIN (3%; matched cells differed by ~1% at W192 and
# W256). Otherwise latent B on it would cost ~a day (its 50-step DiTo decoder makes every eval slow) to re-measure a null effect.
B_TOKS=$TOK_TUNE_SIZE
for z in $TOK_SIZES; do
    [ $z = $TOK_TUNE_SIZE ] && continue
    if python -c "
import sys, predict_fid
st, cap, gain = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
f = lambda i: predict_fid.predict(predict_fid.history(f'{st}/runs/{i}', 'val/guided_fid'), cap, predict_fid.floor_of(f'{st}/runs/{i}'))
big, base = f(sys.argv[4]), f(sys.argv[5])
print(f'>>> latent B on DiTo-{sys.argv[6]}? its S-width cell predicts {big:.2f} vs {base:.2f} on DiTo-{sys.argv[7]} ({big / base - 1:+.1%}; needs < -{gain:.0%})')
sys.exit(0 if big < base * (1 - gain) else 1)" "$STUDY" "$CAP" "${B_TOK_GAIN:-0.03}" m_${z}_w384_frac1 m_${TOK_TUNE_SIZE}_w384_frac1 $z $TOK_TUNE_SIZE; then
        B_TOKS="$B_TOKS $z"
    else
        echo ">>> skipping latent B on DiTo-$z: no gain over DiTo-$TOK_TUNE_SIZE at S width"
    fi
done
echo "$B_TOKS" > "$D/b_tokenizers.txt"
for sys_ in pixel $B_TOKS; do # pixel B, and latent B on each tokenizer that pays off
    if [ $sys_ = pixel ]; then fam=pixel; tok=-; extra=""; else fam=latent; tok=$(tok_last $sys_ 1); extra="--vae=dito:$tok"; fi
    id=b_${sys_}
    # B runs validate the frozen forecast over its whole curve: no convergence stop (the in-loop guided FID-2K flattens for strong
    # pixel models while unguided FID and held-out loss keep improving: pixel B, epochs 20-30). A B run that stopped early under the
    # old rule resumes to the full length; its final evaluation is then redone at the new end (final_eval keys on the last step).
    # a B run that stopped early under the old rule resumes to the full length BEFORE any final evaluation: its last step may have no
    # kept checkpoint (pixel B: the old box was terminated at epoch 55, after the in-loop eval but before ckpt_68805.pt), and train_gen's
    # final evaluation of that step failed and skipped the resume (2026-12-16)
    if [ -e "$(rdir "$id")/converged.json" ] && ! done_ok "${id}_full"; then
        if [ "$fam" = pixel ]; then step "${id}_full" python train_jit.py $PIX_BASE $(cat "$STUDY/args/$id.txt") --out_dir="$(rdir "$id")" --init_from=resume
        else step "${id}_full" python train_latent.py $LAT_BASE $(cat "$STUDY/args/$id.txt") --out_dir="$(rdir "$id")" --init_from=resume; fi
        done_ok "${id}_full" || continue
    fi
    train_gen $id $fam $(gen_width $fam 768) $(length_flags 1) $(recipe $fam 1 768) $extra --converge_tol=0 || continue
    if [ -e "$(rdir "$id")/converged.json" ]; then
        if [ "$fam" = pixel ]; then step "${id}_full" python train_jit.py $PIX_BASE $(cat "$STUDY/args/$id.txt") --out_dir="$(rdir "$id")" --init_from=resume
        else step "${id}_full" python train_latent.py $LAT_BASE $(cat "$STUDY/args/$id.txt") --out_dir="$(rdir "$id")" --init_from=resume; fi
        done_ok "${id}_full" && final_eval "$id" "$fam" || continue
    fi
    fid50k $id $fam
    final_done "$id" && manifest "$id" $fam 768 1 "$tok"
    final_done "$id" && { decay_end "$id" $fam || true; } # B at its end, decayed (the decay model's largest N)
done
step study_b_validation python -c "
import json, glob, os, sys, numpy as np
sys.path.insert(0, '.')
import predict_fid
study = sys.argv[1]; pred = json.load(open(study + '/predictions_w768.json'))
out = {}
for sys_, fam in [('pixel', 'pixel')] + [(z, 'latent-' + z) for z in sys.argv[2].split()]:
    run = f'{study}/runs/b_{sys_}'
    if fam not in pred['families'] or not os.path.isdir(run): continue
    curve = pred['families'][fam]['curve']
    T = np.array([c['presentations'] for c in curve]); F = np.array([c['fid'] for c in curve])
    rows = [{'epochs': e, 'measured': v, 'forecast': float(np.exp(np.interp(np.log(e * predict_fid.FULL_TRAIN), np.log(T), np.log(F))))}
            for e, v in predict_fid.history(run, 'val/guided_fid')]
    f50 = glob.glob(run + '/eval_50k/eval_*.json')
    out[fam] = {'curve': rows, 'fid50k': (lambda r: min(v['fid'] for v in r['final'].values() if isinstance(v, dict)) if r.get('final') else min(r['fid'].values()))(json.load(open(f50[0]))) if f50 else None}
json.dump(out, open(study + '/b_validation.json', 'w'), indent=1)
for fam, r in out.items():
    print(f'>>> B {fam}: FID-50K {r[\"fid50k\"]} | guided curve, forecast / measured: ' + ', '.join(f\"{a['forecast']:.1f}/{a['measured']:.1f}\" for a in r['curve'][-4:]))
" "$STUDY" "$B_TOKS"
step study_frontier_full_b python frontier.py --study=$STUDY
echo "=== full-data study done: $STUDY/frontier.json, frontier.png, b_validation.json"

# ---- 7. the smaller data sizes: tokenizers, N/8 lr (D10), matrices ------------------------------------------------------------------
for f in 0.5 0.25 0.125; do tok_train $TOK_TUNE_SIZE $f; done # DiTo-$TOK_TUNE_SIZE per data size (its own subset)
for fam in pixel latent; do
    base=$([ $fam = pixel ] && echo "$PIX_LR" || echo "$LAT_LR"); s=$([ $fam = pixel ] && echo "$PIX_S" || echo "$LAT_S")
    NS="--study=$STUDY --prefix=tune_${fam}_frac0.125_lr --start=$base --step=2 --budget=3 --target_epochs=$CAP --max_epochs=$CAND_MAX"
    while true; do # a pending candidate is resumed before a new one is proposed
        lr=$(python hp_search.py next $NS) || exit 1
        [ "$lr" = done ] && break
        kl=$(kill_at $(python hp_search.py ids $NS))
        if [ $fam = pixel ]; then short tune_${fam}_frac0.125_lr$lr pixel 0.125 "$kl" $(gen_width pixel 192) $PS --blr=$lr --weight_decay=$(wd_of $s $lr)
        else short tune_${fam}_frac0.125_lr$lr latent 0.125 "$kl" $(width_flags 192) $COND --blr=$lr --weight_decay=$(wd_of $s $lr) --vae=dito:$(tok_last $TOK_TUNE_SIZE 0.125); fi
        cand_check tune_${fam}_frac0.125_lr$lr || exit 1
    done
    w=$(rank ${fam}_lr_frac0.125 $(python hp_search.py ids $NS)) || exit 1
    extend "$w" $fam 0.125 ${fam}_lr_frac0.125 || exit 1
    echo "$fam" > "$STUDY/args/$w.fam"
    echo "$(python -c "print(float('$(lr_of "$w")') / float('$base'))")" > "$D/${fam}_lr_factor_frac0.125.txt"
done
for f in 0.5 0.25 0.125; do matrix $f || exit 1; done
step study_frontier_all python frontier.py --study=$STUDY

# ---- 8. seeds for the most consequential comparison -----------------------------------------------------------------------------
if [ "$RUN_SEEDS" = 1 ]; then
    B_TOKS=$(cat "$D/b_tokenizers.txt")
    need b_pixel_50k $(for z in $B_TOKS; do echo b_${z}_50k; done)
    LB=$(for z in $B_TOKS; do echo "$(eval_fid "$(rdir b_$z)/eval_50k") $z"; done | sort -g | head -1 | cut -d' ' -f2) # the best latent B
    echo ">>> seeds: pixel B vs latent B (DiTo-$LB tokenizer)"
    for seed in 1 2; do
        train_gen b_pixel_seed$seed pixel $(gen_width pixel 768) $(length_flags 1) $(recipe pixel 1 768) --seed=$seed && fid50k b_pixel_seed$seed pixel
        # the tokenizer retrained end to end with this seed, to the same number of updates as the study's checkpoint
        tck=$(tok_last $LB 1); tit=$(echo "$tck" | sed 's/.*ckpt_\([0-9]*\)\.pt/\1/')
        tid=$(tok_id $LB 1 $TOK_LR)_seed$seed
        step "$tid" python train_dito.py --data_dir=$DATA --size=$LB --lr=$TOK_LR --max_updates=$tit $TOK_EVAL \
            --seed=$seed --out_dir="$(rdir "$tid")"
        done_ok "$tid" || continue
        sck=$(rdir "$tid")/ckpt_$tit.pt
        latents "$sck"
        train_gen b_${LB}_seed$seed latent $(width_flags 768) $(length_flags 1) $(recipe latent 1 768) --vae=dito:$sck --seed=$seed && fid50k b_${LB}_seed$seed latent
    done
    python -c "
import json, glob, sys, numpy as np
study, lb = sys.argv[1], sys.argv[2]
def f50(run):
    fs = glob.glob(f'{study}/runs/{run}/eval_50k/eval_*.json')
    if not fs: return None
    r = json.load(open(fs[0])); fin = [v['fid'] for v in r.get('final', {}).values() if isinstance(v, dict)]
    return min(fin) if fin else min(r['fid'].values())
for name, runs in (('pixel B', ['b_pixel', 'b_pixel_seed1', 'b_pixel_seed2']), (f'latent B ({lb})', [f'b_{lb}', f'b_{lb}_seed1', f'b_{lb}_seed2'])):
    v = [x for x in (f50(r) for r in runs) if x is not None]
    print(f'>>> {name}: FID-50K ' + ', '.join(f'{x:.2f}' for x in v) + (f'  mean {np.mean(v):.2f} +- {np.std(v, ddof=1):.2f}' if len(v) > 1 else ''))
" "$STUDY" "$LB" | tee "$D/seeds_summary.txt"
fi

# ---- 9. L (depth transfer) ------------------------------------------------------------------------------------------------------
if [ "$RUN_L" = 1 ]; then
    LFLAGS="--depth=24 --hidden_size=1024 --num_heads=16"
    train_gen l_pixel pixel --model=JiT-L/16 --bottleneck_dim=$(bn_of 1024) --batch_size=512 --gradient_accumulation_steps=2 --compile_mode=blocks $(length_flags 1) $(recipe pixel 1 1024) && fid50k l_pixel pixel
    tok=$(tok_last $(echo $TOK_SIZES | awk '{print $NF}') 1) # the largest tokenizer size
    train_gen l_full latent $LFLAGS --gradient_accumulation_steps=2 $(length_flags 1) $(recipe latent 1 1024) --vae=dito:$tok && fid50k l_full latent
fi
touch runs/queue_logs/study.finished # box 1's keepalive stops here (FIN=study.finished)
echo "=== $(date '+%F %T') study done (or waiting on the steps above); results: $STUDY/frontier.json, frontier.png, ledger.csv, b_validation.json"
