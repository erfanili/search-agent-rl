#!/usr/bin/env bash
# E007 chain (card): runs in card order, 100 steps each (GPUs 4-7, prefix caching off), evaluation after each group
# (Erfan 2026-11-23): G1 S-s1 S-s2 O-s1 O-s2 -> eval G1; G2 N-s0 Sshuf-s0 -> eval G2; G3 S-l01-s0 S-l05-s0 -> eval G3;
# G4 C-s1 (optional run, queued: Erfan 2026-11-23) -> eval G4. Started by E007_pilot.sh when both pilots pass.
#   T1=4608 T2=3072 bash scripts/exp/E007_chain.sh > $DATA_ROOT/logs/E007/chain.log 2>&1
# = E006_chain.sh per run (E006_stop_watch.py length/outcome rule and garble monitor; --regime for arm C; OOM retry once
# at T2; disk guard; stall watchdog -> chain stops), except:
#  - any stop (stop rule, garble, 2nd OOM, disk) -> the run is recorded and stopped, the chain continues (card); what
#    exists is evaluated with its group;
#  - finished run (hf/step_100 confirmed): global_step_100 shards + optimizer state deleted, and the merged hf/step_40,
#    hf/step_80 deleted (card: keep merged 20, 60, 100). A run stopped early keeps all its merged steps and its latest
#    full checkpoint.
# Restart (2026-11-25, after E007-N-s0 died at step 61 on retrieval-server read timeouts):
#   START=<run id> [RESUME_FIRST="<step> <tag>"] T1=4608 T2=3072 bash scripts/exp/E007_chain.sh >> chain.log 2>&1
#   groups before START's group are skipped (already done and evaluated); runs of the current group with a confirmed
#   hf/step_100 count as done; RESUME_FIRST resumes START from ckpt/global_step_<step> (E007_train.sh resume).
#   A training failure from retrieval timeouts ("retrieval failed after") is resumed once from the latest full
#   checkpoint at the same MAX_TOKENS_PER_GPU (like the OOM retry); a second one stops the chain.
set -u
cd "$(dirname "$0")/../.."
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data}
unset PYTORCH_CUDA_ALLOC_CONF
: ${T1:?set T1} ${T2:?set T2}
E=$DATA_ROOT/logs/E007
log() { echo "[$(date '+%F %T')] $*"; }
pid_alive() { local w; w=$(cat $1/ckpt_watch.pid 2>/dev/null); [ -n "$w" ] && kill -0 $w 2>/dev/null; }
free_gb() { df -BG --output=avail /data | tail -1 | tr -dc 0-9; }
NEED=$((36 + 7 + 3))   # E004 full checkpoint 36 GB (model + optimizer + extra state) + merge 6.2 GB + 3 GB
log "E007 chain: T1=$T1 T2=$T2 PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-unset} NEED=${NEED} GB free=$(free_gb) GB"

gpus_free() {
  pkill -u $USER -f '^ray::' 2>/dev/null; .venv-verl/bin/ray stop --force >/dev/null 2>&1
  for i in $(seq 30); do
    u=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1>=4 && $2>1000' | wc -l)
    [ "$u" = 0 ] && return 0; sleep 10
  done
  log "GPUs 4-7 still in use after 5 min"; return 1
}

archive() {     # $1 run dir: this segment's logs -> *.part<k>.*, reward_steps trimmed to the latest full checkpoint
  local d=$1 k=1 L
  while [ -e $d/train.part$k.log ]; do k=$((k + 1)); done
  L=$(cat $d/ckpt/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)
  cp -p $d/reward_steps.jsonl $d/reward_steps.part$k.jsonl
  python3 -c "
import json,sys
L=[l for l in open(sys.argv[1]) if not (json.loads(l)['split']=='train' and json.loads(l)['step']>int(sys.argv[2]))]
open(sys.argv[1],'w').writelines(L)" $d/reward_steps.jsonl $L
  mv $d/train.log $d/train.part$k.log; mv $d/config.txt $d/config.part$k.txt; mv $d/git.diff $d/git.part$k.diff 2>/dev/null
  mv $d/hydra $d/hydra.part$k 2>/dev/null; mv $d/rollouts $d/rollouts.part$k; mv $d/ckpt_watch.log $d/ckpt_watch.part$k.log
  mv $d/stop_watch.jsonl $d/stop_watch.part$k.jsonl 2>/dev/null; mv $d/stop_watch.log $d/stop_watch.part$k.log 2>/dev/null
  log "archived $(basename $d) segment as part$k; reward_steps trimmed to step $L" >&2
  echo $L
}

guard() {       # $1 run dir, $2 training pid: disk guard after each confirmed checkpoint
  local d=$1 checked="" s F
  sleep 120
  while kill -0 $2 2>/dev/null; do
    for s in 20 40 60 80; do
      [[ " $checked " == *" $s "* ]] && continue
      [ -f $d/hf/step_$s/LOAD_OK.json ] || continue
      sleep 180; checked="$checked $s"; F=$(free_gb)
      log "$(basename $d) step $s confirmed; free ${F} GB; NEED ${NEED} GB"
      if [ "$F" -lt "$NEED" ]; then
        echo "after step $s: free ${F} GB < NEED ${NEED} GB (latest full checkpoint kept)" > $d/STOP_DISK
        pkill -u $USER -f "default_local_dir=$d/ckpt"; sleep 30; pkill -u $USER -f '^ray::'
        log "STOP_DISK: $(basename $d) training killed after step $s"; return 1
      fi
    done
    sleep 60
  done
  return 0
}

run_arm() {     # $1 run id. Returns 0 done, 2 arm stopped (stop rule / 2nd OOM / disk), 1 chain stop.
  local arm=$1 d=$E/$1 attempt=1 T=$T1 launch="full" tp sw L k rtry=0
  if [ -n "${2:-}" ]; then L=$(archive $d | tail -1); launch="resume $2"; log "arm $arm: restart resume $2 (latest full checkpoint $L)"; fi
  while true; do
    log "arm $arm attempt $attempt: $launch, MAX_TOKENS_PER_GPU=$T"
    if [ "$launch" = full ]; then
      MAX_TOKENS_PER_GPU=$T bash scripts/exp/E007_train.sh full $arm > $E/$arm-launch.log 2>&1 &
    else
      set -- ${launch#resume }
      MAX_TOKENS_PER_GPU=$T bash scripts/exp/E007_train.sh resume $arm $1 $2 > $E/$arm-$2-launch.log 2>&1 &
    fi
    tp=$!
    sleep 20
    rg=""; [[ $arm == E007-C-* ]] && rg=--regime
    nohup .venv-verl/bin/python scripts/exp/E006_stop_watch.py --run $d $rg > $d/stop_watch.log 2>&1 &
    sw=$!
    ( sleep 600; while kill -0 $tp 2>/dev/null; do   # stall watchdog
        if [ -f $d/train.log ] && [ $(( $(date +%s) - $(stat -c %Y $d/train.log) )) -gt 1800 ]; then
          log "arm $arm: train.log silent for 30 min; killing training (stall)"; echo "stall" > $d/STALL_attempt$attempt
          pkill -u $USER -f "default_local_dir=$d/ckpt"; break
        fi; sleep 60; done ) &
    guard $d $tp; gr=$?
    wait $tp; log "arm $arm attempt $attempt training exit $?"
    sleep 90; kill $sw 2>/dev/null
    while pid_alive $d; do sleep 60; done
    log "arm $arm watcher finished:"; tail -2 $d/ckpt_watch.log
    gpus_free || return 1
    if [ -f $d/hf/step_100/LOAD_OK.json ]; then log "arm $arm done (hf/step_100 confirmed)"; return 0; fi
    if [ -f $d/STOP_GARBLE ]; then log "arm $arm: GARBLE STOP: $(tr '\n' ' ' < $d/STOP_GARBLE); confirmed: $(ls $d/hf 2>/dev/null | tr '\n' ' ')"; return 3; fi
    if [ -f $d/STOP_REGIME ]; then log "arm $arm: REGIME STOP at step 1: $(tr '\n' ' ' < $d/STOP_REGIME)"; return 2; fi
    if [ -f $d/STOP ]; then log "arm $arm: stop rule: $(tr '\n' ' ' < $d/STOP); arm stopped; confirmed: $(ls $d/hf 2>/dev/null | tr '\n' ' ')"; return 2; fi
    if [ $gr = 1 ] || [ -f $d/STOP_DISK ]; then log "arm $arm: disk guard stop; confirmed: $(ls $d/hf 2>/dev/null | tr '\n' ' ')"; return 2; fi
    if ! grep -q "OutOfMemoryError" $d/train.log && grep -q "retrieval failed after" $d/train.log && [ $rtry = 0 ]; then
      L=$(archive $d | tail -1)
      [ "$L" -gt 0 ] && [ -n "$(ls $d/ckpt/global_step_$L/actor/model_world_size_*.pt 2>/dev/null)" ] \
        || { log "arm $arm: retrieval failure, no complete checkpoint to resume from; chain stops"; return 1; }
      k=1; while [ -e $d/base_commit.r$k.txt ]; do k=$((k + 1)); done
      rtry=1; launch="resume $L r$k"
      log "arm $arm: retrieval-server timeout; resuming once from global_step_$L with MAX_TOKENS_PER_GPU=$T"; continue
    fi
    if ! grep -q "OutOfMemoryError" $d/train.log; then log "arm $arm failed without CUDA OOM (stall or other); chain stops"; return 1; fi
    if [ $attempt = 2 ]; then log "arm $arm: second CUDA OOM; arm stopped; confirmed: $(ls $d/hf 2>/dev/null | tr '\n' ' ')"; return 2; fi
    L=$(archive $d | tail -1)
    [ "$L" -gt 0 ] && [ -n "$(ls $d/ckpt/global_step_$L/actor/model_world_size_*.pt 2>/dev/null)" ] \
      || { log "arm $arm: no complete checkpoint to resume from; arm stopped"; return 2; }
    k=1; while [ -e $d/base_commit.r$k.txt ]; do k=$((k + 1)); done
    attempt=2; T=$T2; launch="resume $L r$k"
    log "arm $arm: CUDA OOM; resuming once from global_step_$L with MAX_TOKENS_PER_GPU=$T"
  done
}

finish_run() {  # $1 run id, $2 rc
  local r=$1 d=$E/$1 files gb s
  if [ $2 = 0 ]; then
    files=$(ls $d/ckpt/global_step_100/actor/{model,optim,extra_state}_world_size_*.pt 2>/dev/null)
    if [ -n "$files" ]; then
      gb=$(du -cBG $files | tail -1 | tr -dc 0-9)
      log "deleting $r global_step_100 shards + optimizer state ($(echo $files | wc -w) files, ${gb} GB); hf/step_100: $(tr -d '\n ' < $d/hf/step_100/LOAD_OK.json)"
      rm -f $files
    fi
    for s in 40 80; do
      if [ -d $d/hf/step_$s ]; then
        log "deleting $r merged hf/step_$s ($(du -sBG $d/hf/step_$s | cut -f1)) (card: keep 20, 60, 100)"; rm -rf $d/hf/step_$s
      fi
    done
  else
    log "$r stopped early (rc $2); merged steps kept: $(ls $d/hf 2>/dev/null | tr '\n' ' '); latest full checkpoint kept"
  fi
  log "free /data $(free_gb) GB"
}

eval_group() {  # run ids
  log "evaluating: $*"
  mkdir -p $E/eval
  bash scripts/exp/E007_eval.sh "$@" 2>&1 | tee -a $E/eval/launch.log
  gpus_free || return 1
}

gpus_free || exit 1
START=${START:-}; skipping=0; [ -n "$START" ] && { skipping=1; log "restart: START=$START RESUME_FIRST=${RESUME_FIRST:-none}"; }
for grp in "E007-S-s1 E007-S-s2 E007-O-s1 E007-O-s2" "E007-N-s0 E007-Sshuf-s0" "E007-S-l01-s0 E007-S-l05-s0" "E007-C-s1"; do
  done_runs=""
  if [ $skipping = 1 ]; then
    if [[ " $grp " != *" $START "* ]]; then log "restart: skipping group (done): $grp"; continue; fi
    skipping=0
  fi
  for r in $grp; do
    if [ -n "$START" ] && [ -f $E/$r/hf/step_100/LOAD_OK.json ] && [ $r != "$START" ]; then done_runs="$done_runs $r"; continue; fi
    F=$(free_gb)
    if [ "$F" -lt "$NEED" ]; then log "free ${F} GB < NEED ${NEED} GB before $r; $r NOT started"; echo "before $r: free ${F}" > $E/STOP_DISK_before_$r; continue; fi
    if [ "$r" = "$START" ] && [ -n "${RESUME_FIRST:-}" ]; then run_arm $r "$RESUME_FIRST"; rc=$?; else run_arm $r; rc=$?; fi
    [ $rc = 1 ] && { log "chain stopped in $r"; [ -n "$done_runs" ] && eval_group $done_runs; exit 1; }
    finish_run $r $rc
    done_runs="$done_runs $r"
  done
  [ -n "$done_runs" ] && { eval_group $done_runs || exit 1; }
  log "group done: $grp"
done
log "E007 all done"
