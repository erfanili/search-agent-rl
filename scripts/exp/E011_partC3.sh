#!/usr/bin/env bash
# E011 Decision 5 (Erfan 2026-11-29): 7B P3 with the layered weight sync, during a pause of Part B.
#  0. Part B was paused at the shard boundary (pending shards 4-7 moved to logs/E011/queue.paused.txt); wait until
#     E011_run_AB.sh has exited (shards 0-3 finished; it then writes tables from the 4 finished shards, which the
#     resumed run overwrites).
#  1. Retrieval: 8000 (wiki-18) stays with its encoder on GPU 7 (FAISS on CPU, max encode batch 64); 8002 (not used by
#     training) is stopped; watchdog on 8000 only.
#  2. P3 = attempt-2 P3 (full fine-tuning, ROLLOUT_TP=4, VLLM_MEM 0.4, enforce_eager, gradient checkpointing,
#     param + optimizer + ref offload, lr 1e-6, MAX_TOKENS_PER_GPU 3072, E006 recipe arm S, 3 steps, no checkpoints)
#     with LAYERED_SYNC=1, from the worktree ../sar-layered-sync (agent/layered_sync.py via agent.main_ppo_ls).
#     On CUDA OOM: once more with VLLM_MEM 0.3. Same fail-fast, memory sampling and summaries as E011_partC2.sh;
#     LAYERED_SYNC_LOG=<run>/layered_sync.jsonl (one line per sync per rank).
#  3. Resume Part B: E011_partB_7b.sh (re-queues all 8 qwen7b-instruct shards; finished shards are skipped).
#   nohup bash scripts/exp/E011_partC3.sh >> $DATA_ROOT/logs/E011/partC3/chain.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
WT=$(cd $REPO/../sar-layered-sync && pwd)
WTL=$(cd $REPO/../sar-e011-launcher && pwd)
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache} HF_HUB_OFFLINE=1
E=$DATA_ROOT/logs/E011/partC3
V=$DATA_ROOT/verl_data/e011
PY=$REPO/.venv-verl/bin/python
mkdir -p $E
log() { echo "[$(date '+%F %T')] $*"; }
OOM="CUDA out of memory|OutOfMemoryError|CUDA Error: out of memory"
ERR="$OOM|Traceback \(most recent call last\)"
export E011_TIMING_GLOB="$E/retrieval_timing_*.jsonl"

log "waiting for Part B shards 0-3 (E011_run_AB.sh) to finish"
while pgrep -u $USER -f "bash scripts/exp/E011_run_AB[.]sh" > /dev/null; do sleep 60; done
log "Part B paused: $(tail -n 3 $DATA_ROOT/logs/E011/launch.log | tr '\n' ' ')"

# ---- retrieval: 8000 on GPU 7 only
touch $DATA_ROOT/logs/E011/STOP_WATCHDOG
for i in $(seq 20); do pgrep -u $USER -f 'bash scripts/exp/E011_retrieval_watchdog.sh' > /dev/null || break; sleep 3; done
rm -f $DATA_ROOT/logs/E011/STOP_WATCHDOG
pids=$(pgrep -u $USER -f "retrieval_server.py .*--port 8002$"); [ -n "$pids" ] && { kill $pids; log "stopped 8002 (not used by training)"; }
pids=$(pgrep -u $USER -f "retrieval_server.py .*--port 8000$"); [ -n "$pids" ] && kill $pids; sleep 5
export CMD8000="env CUDA_VISIBLE_DEVICES=7 $WTL/.venv/bin/python $WTL/retrieval/retrieval_server.py --index-dir $DATA_ROOT/index_e5_IVF4096_SQ8 --device cuda --nprobe 64 --threads 32 --max-encode-batch 64 --timing-log $E/retrieval_timing_8000.jsonl --port 8000"
echo "[$(date '+%F %T')] started by E011_partC3.sh (GPU 7 encoder)" >> $DATA_ROOT/index_e5_IVF4096_SQ8/logs/server.log
nohup $CMD8000 >> $DATA_ROOT/index_e5_IVF4096_SQ8/logs/server.log 2>&1 &
for i in $(seq 60); do curl -s -m 10 http://127.0.0.1:8000/health | grep -q ntotal && break; sleep 5; done
log "port 8000: $(curl -s -m 10 http://127.0.0.1:8000/health)"
PORTS="8000" nohup bash scripts/exp/E011_retrieval_watchdog.sh >> $DATA_ROOT/logs/E011/watchdog.log 2>&1 &
log "GPUs 4-7: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 4,5,6,7 | tr '\n' ' '); MemAvailable $(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) GB"

clean_ray() {
  pkill -u $USER -f '^ray::' 2>/dev/null; local i=0
  while pgrep -u $USER -f '^ray::' > /dev/null && [ $i -lt 24 ]; do sleep 5; i=$((i+1)); done
  pgrep -u $USER -f '^ray::' > /dev/null && { $REPO/.venv-verl/bin/ray stop --force > /dev/null 2>&1; sleep 10; }
  return 0
}
pilot() {  # run_id vllm_mem
  local id=$1 vm=$2 out=$E/$1
  rm -rf $out; mkdir -p $out
  { git -C $WT rev-parse HEAD; echo "repo: $WT (branch $(git -C $WT branch --show-current))"; echo "run $id mode full ROLLOUT_TP=4 VLLM_MEM=$vm lr=1e-6 MAX_TOKENS_PER_GPU=3072 ENFORCE_EAGER=True LAYERED_SYNC=1"; } > $out/base_commit.txt
  git -C $WT diff > $out/code.patch; git -C $WT status > $out/git_status.txt
  (cd $WT && tar czf $out/untracked.tgz $(git ls-files --others --exclude-standard | grep -v '^\.venv'))
  clean_ray
  local t0=$(date +%s)
  MODEL=Qwen/Qwen2.5-7B-Instruct MODEL_NAME=qwen2.5-7b-instruct DATA_DIR=$V/mix50sc7b_P2 \
  TRAIN_BATCH=64 MINI_BATCH=32 ROLLOUT_N=5 LR=1e-6 WARMUP_RATIO=0.06 TOTAL_STEPS=3 \
  MAX_PROMPT=1024 MAX_RESPONSE=2048 REWARD=alias_match_strict REWARD_ARM=S ARM_LAM=0.3 ARM_COST=0.20 \
  DEPTH_POLICY=max:3 MAX_TURNS=3 SEED=0 PREFIX_CACHING=False MAX_TOKENS_PER_GPU=3072 VLLM_MEM=$vm ROLLOUT_TP=4 ENFORCE_EAGER=True \
  LAYERED_SYNC=1 LAYERED_SYNC_LOG=$out/layered_sync.jsonl \
  EXTRA_ARGS="" TEST_FREQ=-1 VAL_BEFORE_TRAIN=False SAVE_FREQ=-1 CKPT_KEEP=null RUN_DIR=$out GROUP=E011 \
    timeout 4h bash -c "cd $WT && bash scripts/train_grpo_3b.sh full" > $out/launch.log 2>&1 &
  local tp_=$! first=""
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv,noheader,nounits -i 4,5,6,7 -lms 1000 > $out/mem.csv 2>/dev/null &
  local smi=$!
  ( while kill -0 $tp_ 2>/dev/null; do
      nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits | sed "s/^/$(date +%s.%N | cut -c1-14),/"
      sleep 5; done > $out/procs.csv ) &
  ( last=0; while kill -0 $tp_ 2>/dev/null; do
      n=$(grep -c "step:" $out/train.log 2>/dev/null); n=${n:-0}
      [ "$n" != "$last" ] && { echo "$(date +%s.%N | cut -c1-14),$n" >> $out/steps.csv; last=$n; }
      sleep 1; done ) &
  while kill -0 $tp_ 2>/dev/null; do
    sleep 10
    if [ -z "$first" ] && grep -qE "$ERR" $out/train.log $out/launch.log 2>/dev/null; then first=$(date +%s); log "run $id: error line seen; killing in 60 s if still running"; fi
    if [ -n "$first" ] && [ $(( $(date +%s) - first )) -ge 60 ]; then
      log "run $id: killing (error line seen 60 s ago)"
      pkill -P $tp_; kill $tp_ 2>/dev/null
      for p in $(pgrep -u $USER -f 'agent.main_ppo_ls|verl.trainer.main_ppo'); do kill $p 2>/dev/null; done
      break
    fi
  done
  wait $tp_; RC=$?
  kill $smi 2>/dev/null
  log "run $id exit $RC ($(( $(date +%s) - t0 )) s)"
  clean_ray
  nvidia-smi --query-gpu=uuid,index --format=csv,noheader > $out/gpu_uuid.csv
  local steps=$(grep -c '"split": "train"' $out/reward_steps.jsonl 2>/dev/null); steps=${steps:-0}
  if [ $RC = 0 ] && [ $steps -ge 3 ]; then WHY=ok
  elif grep -qE "$OOM" $out/train.log $out/launch.log 2>/dev/null; then WHY=oom
  else WHY=other; fi
  log "run $id result: $WHY (train steps logged: $steps)"
  $PY scripts/exp/E011_partC2_summary.py $out > $out/summary_c2.md 2>&1
  [ -f $out/reward_steps.jsonl ] && $PY scripts/exp/E006_pilot_summary.py $out > $out/summary.md 2>&1
}
pilot E011-7B-S-P3-full-tp4-ls 0.4
if [ $WHY = oom ]; then
  log "OOM at VLLM_MEM 0.4; retrying once with VLLM_MEM 0.3"
  pilot E011-7B-S-P3-full-tp4-ls-m0.3 0.3
fi
log "Decision 5 done: last result $WHY"

# ---- resume Part B (all 8 shards re-queued; shards with run.json are skipped)
log "resuming Part B"
nohup bash scripts/exp/E011_partB_7b.sh >> $DATA_ROOT/logs/E011/partB_7b.log 2>&1 &
log "E011_partB_7b.sh started (pid $!)"
