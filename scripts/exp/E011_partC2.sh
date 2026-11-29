#!/usr/bin/env bash
# E011 Part C, attempt 2 (Erfan 2026-11-29): 7B feasibility pilots P1 -> P2 -> P3, stopping at the first that completes
# 3 GRPO steps of arm S (E006 recipe as in E011_partC.sh; no checkpoints; data verl_data/e011/mix50sc7b_P2), GPUs 4-7.
#  P1  LoRA r32 / alpha 64 / all-linear, lr 1e-5, ROLLOUT_TP=4, VLLM_MEM 0.5, enforce_eager, gradient checkpointing,
#      actor param + optimizer offload, rollout.layered_summon=True (+ rollout.load_format=safetensors, which verl 0.5.0
#      requires for layered summon: base model preloaded in vLLM), reference = actor with the adapter disabled (verl does
#      this itself when lora_rank > 0: no separate ref model), MAX_TOKENS_PER_GPU 3072.
#  P2  as P1 with ROLLOUT_TP=2; only if P1 failed for a reason other than OOM.
#  P3  full fine-tuning, ROLLOUT_TP=4, VLLM_MEM 0.4, enforce_eager, gradient checkpointing, param + optimizer + ref offload,
#      lr 1e-6, MAX_TOKENS_PER_GPU 3072; only if host MemAvailable >= 100 GB (optimizer states ~85 GB).
# Runs from the worktree ../sar-e011-launcher (base commit, code.patch, git status in each run dir).
# Retrieval: e5 fp16 query encoders of 8000 (wiki-18) and 8001 (MuSiQue dev) on GPU 7, max encode batch 64, FAISS on CPU;
#   GPU-7 memory at idle and under load -> retrieval_mem.json; per-request timing -> retrieval_timing_<port>.jsonl.
# Fail-fast: a CUDA OOM or a Python traceback in train.log or launch.log -> the run is killed 60 s after the first such
#   line (checked every 10 s, so within ~70 s) and the chain moves on.
# OOM only on GPU 7 -> encoders moved to CPU and that pilot rerun once.
# Memory: nvidia-smi every 1 s (GPUs 4-7: mem.csv), compute apps every 5 s (procs.csv), step-line arrival times (steps.csv);
#   phases from verl's per-step timings in E011_partC2_summary.py.
#   nohup bash scripts/exp/E011_partC2.sh >> $DATA_ROOT/logs/E011/partC2/chain.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
WT=$(cd $REPO/../sar-e011-launcher && pwd)
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache} HF_HUB_OFFLINE=1
E=$DATA_ROOT/logs/E011/partC2
V=$DATA_ROOT/verl_data/e011
PY=$REPO/.venv-verl/bin/python
mkdir -p $E
log() { echo "[$(date '+%F %T')] $*"; }
OOM="CUDA out of memory|OutOfMemoryError|CUDA Error: out of memory"
ERR="$OOM|Traceback \(most recent call last\)"

# ---- preflight
log "preflight"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 4,5,6,7 | tee $E/preflight_gpu.txt
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 4,5,6,7 | awk '$1 > 100' | wc -l)
[ $busy = 0 ] || { log "GPUs 4-7 not empty; stopping"; exit 1; }
for p in 8000 8001; do ps -eo cmd | grep "retrieval_server.py .*--port $p$" | grep -v grep | grep -oE "\-\-device [a-z0-9:]+" | sed "s/^/port $p: /"; done | tee $E/preflight_retrieval.txt
MEMAVAIL_GB=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo); log "MemAvailable ${MEMAVAIL_GB} GB; free disk $(df -h /data | tail -1 | awk '{print $4}')"

# ---- retrieval: encoders on GPU 7
gpu_cmd() {  # port index_dir extra
  echo "env CUDA_VISIBLE_DEVICES=7 $WT/.venv/bin/python $WT/retrieval/retrieval_server.py --index-dir $2 --device cuda $3 --max-encode-batch 64 --timing-log $E/retrieval_timing_$1.jsonl --port $1"
}
cpu_cmd() {  # port index_dir extra
  echo "$WT/.venv/bin/python $WT/retrieval/retrieval_server.py --index-dir $2 --device cpu $3 --max-encode-batch 64 --timing-log $E/retrieval_timing_$1.jsonl --port $1"
}
declare -A IDX=([8000]=$DATA_ROOT/index_e5_IVF4096_SQ8 [8001]=$DATA_ROOT/corpus_musique/index_flat)
declare -A XA=([8000]="--nprobe 64 --threads 32" [8001]="--threads 8")
start_servers() {  # gpu|cpu
  touch $DATA_ROOT/logs/E011/STOP_WATCHDOG
  for i in $(seq 20); do pgrep -u $USER -f 'bash scripts/exp/E011_retrieval_watchdog.sh' > /dev/null || break; sleep 3; done
  for p in 8000 8001; do
    pids=$(pgrep -u $USER -f "retrieval_server.py .*--port $p$"); [ -n "$pids" ] && kill $pids; sleep 5
    if [ $1 = gpu ]; then c=$(gpu_cmd $p ${IDX[$p]} "${XA[$p]}"); else c=$(cpu_cmd $p ${IDX[$p]} "${XA[$p]}"); fi
    export CMD$p="$c"
    echo "[$(date '+%F %T')] started by E011_partC2.sh ($1)" >> ${IDX[$p]}/logs/server.log
    nohup $c >> ${IDX[$p]}/logs/server.log 2>&1 &
  done
  for p in 8000 8001; do for i in $(seq 60); do curl -s -m 10 http://127.0.0.1:$p/health | grep -q ntotal && break; sleep 5; done; log "port $p ($1): $(curl -s -m 10 http://127.0.0.1:$p/health)"; done
  PORTS="8000 8001" nohup bash scripts/exp/E011_retrieval_watchdog.sh >> $DATA_ROOT/logs/E011/watchdog.log 2>&1 &
}
start_servers gpu
python3 scripts/exp/E011_retrieval_load.py --ports 8000 8001 --out $E/retrieval_mem.json > $E/retrieval_load.log 2>&1
log "retrieval GPU-7 memory: $(tail -1 $E/retrieval_load.log)"

# ---- one pilot
clean_ray() {
  pkill -u $USER -f '^ray::' 2>/dev/null; local i=0
  while pgrep -u $USER -f '^ray::' > /dev/null && [ $i -lt 24 ]; do sleep 5; i=$((i+1)); done
  pgrep -u $USER -f '^ray::' > /dev/null && { $REPO/.venv-verl/bin/ray stop --force > /dev/null 2>&1; sleep 10; }
  return 0
}
pilot() {  # run_id mode(lora|full) tp vllm_mem
  local id=$1 mode=$2 tp=$3 vm=$4 out=$E/$1 lr=1e-6 extra=""
  [ $mode = lora ] && { lr=1e-5; extra="actor_rollout_ref.model.lora_rank=32 actor_rollout_ref.model.lora_alpha=64 actor_rollout_ref.model.target_modules=all-linear actor_rollout_ref.rollout.layered_summon=True actor_rollout_ref.rollout.load_format=safetensors"; }
  rm -rf $out; mkdir -p $out
  { git -C $WT rev-parse HEAD; echo "repo: $WT (branch $(git -C $WT branch --show-current))"; echo "run $id mode $mode ROLLOUT_TP=$tp VLLM_MEM=$vm lr=$lr MAX_TOKENS_PER_GPU=3072 ENFORCE_EAGER=True EXTRA_ARGS=$extra"; } > $out/base_commit.txt
  git -C $WT diff > $out/code.patch; git -C $WT status > $out/git_status.txt
  clean_ray
  local t0=$(date +%s)
  MODEL=Qwen/Qwen2.5-7B-Instruct MODEL_NAME=qwen2.5-7b-instruct DATA_DIR=$V/mix50sc7b_P2 \
  TRAIN_BATCH=64 MINI_BATCH=32 ROLLOUT_N=5 LR=$lr WARMUP_RATIO=0.06 TOTAL_STEPS=3 \
  MAX_PROMPT=1024 MAX_RESPONSE=2048 REWARD=alias_match_strict REWARD_ARM=S ARM_LAM=0.3 ARM_COST=0.20 \
  DEPTH_POLICY=max:3 MAX_TURNS=3 SEED=0 PREFIX_CACHING=False MAX_TOKENS_PER_GPU=3072 VLLM_MEM=$vm ROLLOUT_TP=$tp ENFORCE_EAGER=True \
  EXTRA_ARGS="$extra" TEST_FREQ=-1 VAL_BEFORE_TRAIN=False SAVE_FREQ=-1 CKPT_KEEP=null RUN_DIR=$out GROUP=E011 \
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
      for p in $(pgrep -u $USER -f 'verl.trainer.main_ppo'); do kill $p 2>/dev/null; done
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
  OOM_GPUS=""
  if [ $WHY = oom ]; then
    OOM_GPUS=$($PY - $out <<'EOF'
import re, sys, csv
out = sys.argv[1]
uu = dict(l.strip().split(", ") for l in open(f"{out}/gpu_uuid.csv"))
pg = {}
for r in csv.reader(open(f"{out}/procs.csv")):
    if len(r) >= 4: pg[r[2].strip()] = uu.get(r[1].strip(), "?")
txt = open(f"{out}/launch.log", errors="replace").read()
L = [l for l in txt.splitlines() if re.search(r"CUDA out of memory|OutOfMemoryError|CUDA Error: out of memory", l)]
pids = sorted({m.group(1) for l in L for m in [re.search(r"pid=(\d+)", l)] if m})
rep = any("repeated" in l for l in L)
print(",".join(sorted({pg.get(p, "?") for p in pids})) + (" (+repeated lines)" if rep else ""))
EOF
)
  fi
  log "run $id result: $WHY (train steps logged: $steps)${OOM_GPUS:+; OOM on GPU(s) $OOM_GPUS}"
  $PY scripts/exp/E011_partC2_summary.py $out > $out/summary_c2.md 2>&1
  [ -f $out/reward_steps.jsonl ] && $PY scripts/exp/E006_pilot_summary.py $out > $out/summary.md 2>&1
}
gpu7_only() { [ "$OOM_GPUS" = "7" ]; }
run_pilot() {  # same args; OOM only on GPU 7 -> encoders to CPU, rerun once
  pilot "$@"
  if [ $WHY = oom ] && gpu7_only; then
    log "run $1: OOM only on GPU 7; moving the encoders to CPU and rerunning once"
    start_servers cpu
    pilot "$1-enccpu" "${@:2}"
  fi
}

OK=""
run_pilot E011-7B-S-P1-lora-tp4 lora 4 0.5
[ $WHY = ok ] && OK=P1
if [ -z "$OK" ] && [ $WHY != oom ]; then
  run_pilot E011-7B-S-P2-lora-tp2 lora 2 0.5
  [ $WHY = ok ] && OK=P2
fi
if [ -z "$OK" ]; then
  MEMAVAIL_GB=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if [ $MEMAVAIL_GB -ge 100 ]; then
    log "P3: MemAvailable ${MEMAVAIL_GB} GB (>= 100)"
    run_pilot E011-7B-S-P3-full-tp4 full 4 0.4
    [ $WHY = ok ] && OK=P3
  else
    log "P3 skipped: MemAvailable ${MEMAVAIL_GB} GB < 100 GB"
  fi
fi
log "attempt 2 done: ${OK:-no pilot completed 3 steps}"
