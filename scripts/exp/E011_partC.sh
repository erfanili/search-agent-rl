#!/usr/bin/env bash
# E011 Part C (7B single-hop feasibility pilot; Erfan 2026-11-28: run first, right after E010). GPUs 4-7.
#  0. waits for E010 (logs/E010/launch.log "tables exit"); disk check (card).
#  1. E011_partC_data.py label (GPU 4) -> mix -> sc (GPU 4) -> data (P2 / P6 / P2-MH parquets).
#  2. 3 GRPO steps of arm S from Qwen2.5-7B-Instruct = E006 recipe (E006_train.sh settings: 64 x 5, mini 32, lr 1e-6,
#     warmup ratio 0.06, KL 0.001, T 1.0, max:3, 2,048-token episodes, prompts <= 1,024, seed 0, alias_match_strict,
#     arm S lam 0.3, PREFIX_CACHING=False), full fine-tuning (FSDP, param + optimizer offload, ref offload: launcher
#     defaults), no checkpoint (SAVE_FREQ=-1), run from the main repo (scripts/train_grpo_3b.sh unchanged).
#     MAX_TOKENS_PER_GPU 4608 (E006), on CUDA OOM 3072 (card). If vLLM cannot allocate its KV cache at VLLM_MEM 0.7
#     (launcher default), the same attempt is retried once with VLLM_MEM 0.85.* If 3072 OOMs: LoRA (rank 64, alpha
#     128, all-linear, lr 1e-5; card) via EXTRA_ARGS, run FROM the worktree ../sar-e011-launcher
#     (feat/e011-launcher-extra, unmerged; Erfan 2026-11-28); base commit, code.patch, git status in the run dir.
#  3. step-1 numbers under P6 and P2-MH: 1-step runs (no checkpoint) with the config that ran in 2. (step-1 rollouts
#     are generated before the update; Erfan 2026-11-28)
#  4. E006_pilot_summary.py for every run -> logs/E011/partC/<run>/summary.md
#   nohup bash scripts/exp/E011_partC.sh >> $DATA_ROOT/logs/E011/partC/launch.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
WT=$(cd $REPO/../sar-e011-launcher && pwd)   # LoRA runs only (EXTRA_ARGS)
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache} HF_HUB_OFFLINE=1
E=$DATA_ROOT/logs/E011/partC
V=$DATA_ROOT/verl_data/e011
PY=.venv-verl/bin/python
mkdir -p $E
log() { echo "[$(date '+%F %T')] $*"; }
log "waiting for E010"
until grep -q "tables exit" $DATA_ROOT/logs/E010/launch.log 2>/dev/null; do sleep 60; done
log "E010 done; free disk on /data: $(df -h /data | tail -1 | awk '{print $4 " free of " $2 " (" $5 " used)"}')"
# ---- 1. data
[ -f $V/label_run_7b.json ] || { CUDA_VISIBLE_DEVICES=4 $PY scripts/exp/E011_partC_data.py label > $E/label.log 2>&1 || { log "label failed"; exit 1; }; log "label done"; }
[ -f $V/mix_meta_7b.json ] || { $PY scripts/exp/E011_partC_data.py mix > $E/mix.log 2>&1 || { log "mix failed"; exit 1; }; log "mix done"; }
[ -f $V/sc_run_7b.json ] || { CUDA_VISIBLE_DEVICES=4 $PY scripts/exp/E011_partC_data.py sc > $E/sc.log 2>&1 || { log "sc failed"; exit 1; }; log "sc done"; }
[ -f $V/mix50sc7b_P2-MH/train.parquet ] || { $PY scripts/exp/E011_partC_data.py data > $E/data.log 2>&1 || { log "data failed"; exit 1; }; log "data done"; }
# ---- retrieval watchdog (wiki-18 only during Part C)
pgrep -u $USER -f E011_retrieval_watchdog.sh > /dev/null || PORTS=8000 nohup bash scripts/exp/E011_retrieval_watchdog.sh >> $DATA_ROOT/logs/E011/watchdog.log 2>&1 &
# ---- training runs
OOM="CUDA out of memory|OutOfMemoryError|CUDA Error: out of memory"
ERR="$OOM|No available memory for the cache blocks"
clean_ray() {  # 2026-11-29: wait for Ray workers to exit (the 2026-11-28 19:12 LoRA attempt was refused by the launcher's leftover-Ray check)
  pkill -u $USER -f '^ray::' 2>/dev/null; local i=0
  while pgrep -u $USER -f '^ray::' > /dev/null && [ $i -lt 24 ]; do sleep 5; i=$((i+1)); done
  pgrep -u $USER -f '^ray::' > /dev/null && { $REPO/.venv-verl/bin/ray stop --force > /dev/null 2>&1; sleep 10; }
  return 0
}
train() {  # run_id steps data_cond T vllm_mem [lora]
  local id=$1 steps=$2 cond=$3 T=$4 vm=$5 lora=${6:-} out=$E/$1 lr=1e-6 extra="" dir=$REPO
  [ -n "$lora" ] && { lr=1e-5; dir=$WT; extra="actor_rollout_ref.model.lora_rank=64 actor_rollout_ref.model.lora_alpha=128 actor_rollout_ref.model.target_modules=all-linear"; }
  rm -rf $out; mkdir -p $out
  { git -C $dir rev-parse HEAD; echo "repo: $dir (branch $(git -C $dir branch --show-current))"; echo "run $id steps $steps data $cond MAX_TOKENS_PER_GPU=$T VLLM_MEM=$vm lora=${lora:-no} lr=$lr"; } > $out/base_commit.txt
  git -C $dir diff > $out/code.patch; git -C $dir status > $out/git_status.txt
  clean_ray
  local t0=$(date +%s)
  MODEL=Qwen/Qwen2.5-7B-Instruct MODEL_NAME=qwen2.5-7b-instruct DATA_DIR=$V/mix50sc7b_$cond \
  TRAIN_BATCH=64 MINI_BATCH=32 ROLLOUT_N=5 LR=$lr WARMUP_RATIO=0.06 TOTAL_STEPS=$steps \
  MAX_PROMPT=1024 MAX_RESPONSE=2048 REWARD=alias_match_strict REWARD_ARM=S ARM_LAM=0.3 ARM_COST=0.20 \
  DEPTH_POLICY=max:3 MAX_TURNS=3 SEED=0 PREFIX_CACHING=False MAX_TOKENS_PER_GPU=$T VLLM_MEM=$vm EXTRA_ARGS="$extra" \
  TEST_FREQ=-1 VAL_BEFORE_TRAIN=False SAVE_FREQ=-1 CKPT_KEEP=null RUN_DIR=$out GROUP=E011 \
    timeout 4h bash -c "cd $dir && bash scripts/train_grpo_3b.sh full" > $out/launch.log 2>&1 &
  local tp=$!
  # stall guard (2026-11-28: T4608 OOMed in vLLM wake_up at 17:36 and the job hung until killed at ~19:02):
  # kill the attempt if train.log shows an error and has not grown for 5 minutes
  while kill -0 $tp 2>/dev/null; do
    sleep 60
    if grep -qE "$ERR" $out/train.log $out/launch.log 2>/dev/null && [ $(( $(date +%s) - $(stat -c %Y $out/train.log) )) -gt 300 ]; then
      log "run $id: error in train.log and no output for 5 min; killing"; pkill -P $tp; kill $tp; pkill -u $USER -f 'verl.trainer.main_ppo'; break
    fi
  done
  wait $tp; RC=$?
  log "run $id exit $RC ($(( $(date +%s) - t0 )) s)"
  clean_ray
  if [ $RC = 0 ] && [ $(grep -c '"split": "train"' $out/reward_steps.jsonl 2>/dev/null || echo 0) -ge $steps ]; then WHY=ok
  elif grep -qE "$OOM" $out/train.log $out/launch.log 2>/dev/null; then WHY=oom
  elif grep -qE "No available memory for the cache blocks|larger than the available KV cache memory" $out/train.log $out/launch.log 2>/dev/null; then WHY=kv
  else WHY=other; fi
  log "run $id result: $WHY"
}
OK=""
# SKIP_FULL=1 (relaunch 2026-11-29): full fine-tuning already OOMed at T4608 and T3072; go straight to LoRA
if [ "${SKIP_FULL:-0}" = 1 ]; then WHY=oom; TS=""; fi
for T in ${TS-4608 3072}; do   # TS=3072 relaunch 2026-11-28 19:02 (T4608 OOMed); SKIP_FULL=1 relaunch 2026-11-29
  for vm in 0.7 0.85; do
    train E011-7B-S-full-T$T-m$vm 3 P2 $T $vm
    [ $WHY = kv ] && continue
    break
  done
  [ $WHY = ok ] && { OK="$T $vm"; break; }
  [ $WHY = oom ] && continue
  log "stopping: run failed for a reason other than OOM ($WHY); see $E/E011-7B-S-full-T$T-m$vm"; break
done
if [ -z "$OK" ] && [ "${WHY:-}" = oom ]; then
  # LoRA retry from the worktree ../sar-e011-launcher (feat/e011-launcher-extra, unmerged; Erfan 2026-11-28)
  for vm in 0.7 0.85; do
    train E011-7B-S-lora-T3072-m$vm 3 P2 3072 $vm lora
    [ $WHY = kv ] && continue; break
  done
  [ $WHY = ok ] && OK="3072 $vm lora"
fi
for d in $E/E011-7B-*/; do [ -f $d/reward_steps.jsonl ] && $PY scripts/exp/E006_pilot_summary.py $d > $d/summary.md 2>&1; done
[ -z "$OK" ] && { log "Part C: no 7B configuration completed 3 steps; stopping (Erfan: report before any Part B)"; exit 2; }
log "Part C: 3 steps completed with MAX_TOKENS_PER_GPU / VLLM_MEM / mode = $OK"
set -- $OK
for cond in P6 P2-MH; do
  train E011-7B-S-step1-$cond 1 $cond $1 $2 ${3:-}
  [ -f $E/E011-7B-S-step1-$cond/reward_steps.jsonl ] && $PY scripts/exp/E006_pilot_summary.py $E/E011-7B-S-step1-$cond > $E/E011-7B-S-step1-$cond/summary.md 2>&1
done
log "Part C done"
