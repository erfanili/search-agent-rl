#!/usr/bin/env bash
# E009 full run (card; after the pilot passes): shared job queue on GPUs 4-7 (flock), in order:
#   Part B source rollouts (E009_rollout.py) for qwen7b-instruct, E006-S-s0, qwen3b-instruct;
#   Part A (E009_partA.py) for the same 3 models;
#   Part B points (E009_points.py) are appended when a model's rollout finishes, hidden states / S5 (E009_hidden.py)
#   when its points finish. Then E009_tables.py. Logs: $DATA_ROOT/logs/E009/launch.log; per job <dir>/<job>.log.
# Retrieval watchdog (as E008): E009_retrieval_watchdog.sh must be running; a vLLM job is rerun once (from scratch;
# outputs are written only at the end) if it failed with "retrieval failed" in its log or a server restart was
# detected while it ran. A job whose output run file exists is skipped.
#   nohup bash scripts/exp/E009_retrieval_watchdog.sh >> $DATA_ROOT/logs/E009/watchdog.log 2>&1 &   (first)
#   nohup bash scripts/exp/E009_run.sh >> $DATA_ROOT/logs/E009/launch.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache} HF_HUB_OFFLINE=1
E=$DATA_ROOT/logs/E009
Q=$E/queue.txt
: > $Q
for m in qwen7b-instruct E006-S-s0 qwen3b-instruct; do echo "roll $m" >> $Q; done
for m in qwen7b-instruct E006-S-s0 qwen3b-instruct; do echo "partA $m" >> $Q; done
log() { echo "[$(date '+%F %T')] $*"; }
restarted_during() {
  python3 - "$1" "$2" "$E/retrieval_restarts.jsonl" <<'PY'
import json, sys, time, os
a, b, f = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
R = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
t = lambda s: time.mktime(time.strptime(s, "%Y-%m-%d %H:%M:%S"))
sys.exit(0 if any(a <= t(r["detected"]) <= b for r in R) else 1)
PY
}
run_job() {  # gpu, kind, model
  local g=$1 kind=$2 m=$3 d cmd done_f lg rc t0 t1 why attempt next=""
  case $kind in
    roll)  d=$E/partB/$m; done_f=$d/rollout_run.json; lg=$d/rollout.log; cmd="timeout 4h .venv-verl/bin/python scripts/exp/E009_rollout.py --model $m"; next="pts $m" ;;
    pts)   d=$E/partB/$m; done_f=$d/points_run.json; lg=$d/points.log; cmd="timeout 6h .venv-verl/bin/python scripts/exp/E009_points.py --model $m"; next="hid $m" ;;
    hid)   d=$E/partB/$m; done_f=$d/hidden_run.json; lg=$d/hidden.log; cmd="timeout 4h .venv-verl/bin/python scripts/exp/E009_hidden.py --model $m" ;;
    partA) d=$E/partA/$m; done_f=$d/run.json; lg=$d/run.log; cmd="timeout 8h .venv-verl/bin/python scripts/exp/E009_partA.py --model $m" ;;
  esac
  mkdir -p $d
  if [ -f $done_f ]; then log "GPU $g $kind $m: done file exists, skipped"; rc=0
  else
    for attempt in 1 2; do
      t0=$(date +%s)
      CUDA_VISIBLE_DEVICES=$g $cmd > $lg 2>&1; rc=$?
      t1=$(date +%s)
      why=""
      [ $rc != 0 ] && grep -q "retrieval failed" $lg && why="retrieval error in log"
      [[ $kind == roll || $kind == partA ]] && restarted_during $t0 $t1 && why="${why:+$why; }retrieval server restarted during the job"
      log "GPU $g $kind $m attempt $attempt exit $rc${why:+ ($why)}"
      if [ -n "$why" ] && [ $attempt = 1 ]; then
        mv $lg ${lg%.log}.attempt1.log; [ -f $done_f ] && mv $done_f ${done_f%.json}.attempt1.json
        log "GPU $g $kind $m: rerunning once"; continue
      fi
      break
    done
  fi
  [[ $rc == 0 && -n $next ]] && flock $Q.lock sh -c "echo '$next' >> $Q"
  log "GPU $g $kind $m exit $rc"
}
worker() {
  local g=$1 j
  while true; do
    j=$(flock $Q.lock sh -c "head -n1 $Q; sed -i 1d $Q")
    if [ -z "$j" ]; then
      [ $(ls $E/.busy_* 2>/dev/null | wc -l) -eq 0 ] && break
      sleep 60; continue
    fi
    touch $E/.busy_$g
    run_job $g $j
    rm -f $E/.busy_$g
  done
}
pgrep -u $USER -f "E009_retrieval_watchdog.sh" > /dev/null || { log "retrieval watchdog not running; start it first"; exit 1; }
log "E009 run: $(wc -l < $Q) jobs queued (points / hidden jobs are appended)"
rm -f $E/.busy_*
for g in 4 5 6 7; do worker $g & done
wait
log "all jobs done"
.venv-verl/bin/python scripts/exp/E009_tables.py > $E/tables.log 2>&1
log "tables exit $?"
touch $E/STOP_WATCHDOG
