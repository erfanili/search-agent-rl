#!/usr/bin/env bash
# E008 full run (card; after the pilot passes): shared job queue on GPUs 4-7 (flock), in order:
#   Part B rollouts: 7 models x {P2, P6, P2-MH} on all 1,600 questions (7B first, it is slowest);
#     qwen3b-instruct / E006-S-s0 / qwen7b-instruct under P2 with --save-contexts (Part C input; rev 2 adds 7B);
#     MuSiQue questions retrieve from the closed corpus (localhost:8001), 2Wiki / HotpotQA from wiki-18 (8000);
#   Part A labels: E008_labels.py for qwen3b-base, qwen3b-instruct, searchr1-3b, qwen7b-instruct;
#   Part C: E008_cf.py for qwen3b-instruct, E006-S-s0, qwen7b-instruct (queued after their P2 rollout finishes).
# Then E008_tables.py. Logs: $DATA_ROOT/logs/E008/launch.log; per job <out>/run.log.
#   nohup bash scripts/exp/E008_retrieval_watchdog.sh >> $DATA_ROOT/logs/E008/watchdog.log 2>&1 &   (first)
#   nohup bash scripts/exp/E008_run.sh >> $DATA_ROOT/logs/E008/launch.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache}
E=$DATA_ROOT/logs/E008
mkdir -p $E
Q=$E/queue.txt
: > $Q
for c in P2 P6 P2-MH; do echo "roll qwen7b-instruct $c" >> $Q; done
for m in qwen3b-instruct E006-S-s0; do echo "roll $m P2" >> $Q; done
for m in qwen3b-base qwen3b-instruct searchr1-3b E006-S-s0 E006-O-s0 E007-N-s0; do for c in P2 P6 P2-MH; do
  [[ $c == P2 && ( $m == qwen3b-instruct || $m == E006-S-s0 ) ]] && continue  # queued above
  echo "roll $m $c" >> $Q
done; done
for m in qwen7b-instruct qwen3b-base qwen3b-instruct searchr1-3b; do echo "label $m" >> $Q; done
log() { echo "[$(date '+%F %T')] $*"; }
# Retrieval watchdog (Erfan 2026-11-28): E008_retrieval_watchdog.sh probes ports 8000 and 8001 and restarts a server
# that does not answer within 60 s, logging to retrieval_restarts.jsonl. A job is rerun once (from scratch; cells
# write their outputs only at the end) if it failed with a retrieval error in its log, or if a restart was detected
# while it ran (then even a job that exited 0 is rerun once, since its episodes may have seen the outage). A job whose
# run.json already exists is skipped (restart of this script).
restarted_during() {  # start, end (epoch s) -> 0 if a restart was detected in [start, end]
  python3 - "$1" "$2" "$E/retrieval_restarts.jsonl" <<'PY'
import json, sys, time, os
a, b, f = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
R = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
t = lambda s: time.mktime(time.strptime(s, "%Y-%m-%d %H:%M:%S"))
sys.exit(0 if any(a <= t(r["detected"]) <= b for r in R) else 1)
PY
}
run_job() {  # gpu, job words
  local g=$1; shift
  local kind=$1 m=$2 c=${3:-} d rc sc="" cmd attempt t0 t1 why
  case $kind in
    roll) d=$E/rollouts/$m/$c; [[ $c == P2 && ( $m == qwen3b-instruct || $m == E006-S-s0 || $m == qwen7b-instruct ) ]] && sc=--save-contexts
          cmd="timeout 6h .venv-verl/bin/python scripts/exp/E008_rollout.py --model $m --cond $c $sc" ;;
    label) d=$E/labels/$m; cmd="timeout 3h .venv-verl/bin/python scripts/exp/E008_labels.py --model $m" ;;
    cf) d=$E/partC/$m; cmd="timeout 4h .venv-verl/bin/python scripts/exp/E008_cf.py --model $m" ;;
  esac
  mkdir -p $d
  if [ -f $d/run.json ]; then log "GPU $g $kind $m $c: run.json exists, skipped"; rc=0
  else
    for attempt in 1 2; do
      t0=$(date +%s)
      CUDA_VISIBLE_DEVICES=$g $cmd > $d/run.log 2>&1; rc=$?
      t1=$(date +%s)
      why=""
      [ $rc != 0 ] && grep -q "retrieval failed" $d/run.log && why="retrieval error in log"
      [ $kind != label ] && restarted_during $t0 $t1 && why="${why:+$why; }retrieval server restarted during the job"
      log "GPU $g $kind $m $c attempt $attempt exit $rc${why:+ ($why)}"
      if [ -n "$why" ] && [ $attempt = 1 ]; then
        mv $d/run.log $d/run.attempt1.log; [ -f $d/run.json ] && mv $d/run.json $d/run.attempt1.json
        [ -f $d/samples.jsonl ] && mv $d/samples.jsonl $d/samples.attempt1.jsonl
        [ -f $d/points.jsonl ] && mv $d/points.jsonl $d/points.attempt1.jsonl
        log "GPU $g $kind $m $c: rerunning once"; continue
      fi
      break
    done
  fi
  # Part C becomes available once the context-saving P2 rollout exists
  [[ $kind == roll && $rc == 0 && -n $sc ]] && flock $Q.lock sh -c "echo 'cf $m' >> $Q"
  log "GPU $g $kind $m $c exit $rc"
}
worker() {
  local g=$1 j idle=0
  while true; do
    j=$(flock $Q.lock sh -c "head -n1 $Q; sed -i 1d $Q")
    if [ -z "$j" ]; then
      # Part C jobs are appended when their rollouts finish: wait while any worker is still running a rollout
      [ $(ls $E/.busy_* 2>/dev/null | wc -l) -eq 0 ] && break
      sleep 60; continue
    fi
    touch $E/.busy_$g
    run_job $g $j
    rm -f $E/.busy_$g
  done
}
pgrep -u $USER -f "E008_retrieval_watchdog.sh" > /dev/null || { log "retrieval watchdog not running; start it first"; exit 1; }
log "E008 run: $(wc -l < $Q) jobs queued"
rm -f $E/.busy_*
for g in 4 5 6 7; do worker $g & done
wait
log "all jobs done"
.venv-verl/bin/python scripts/exp/E008_tables.py > $E/tables.log 2>&1
log "tables exit $?"
touch $E/STOP_WATCHDOG
