#!/usr/bin/env bash
# E010 full run (card; after the pilot passes): job queue on GPUs 4-7 (flock): E010_forks.py for qwen7b-instruct,
# E006-S-s0, E006-O-s0, E007-N-s0, qwen3b-instruct; then E010_tables.py.
# Logs: $DATA_ROOT/logs/E010/launch.log; per job <model>/run.log. Retrieval watchdog E010_retrieval_watchdog.sh must
# be running; a job is rerun once (from scratch; outputs are written only at the end) if it failed with "retrieval
# failed" in its log or a server restart was detected while it ran. A job whose run.json exists is skipped.
#   nohup bash scripts/exp/E010_retrieval_watchdog.sh >> $DATA_ROOT/logs/E010/watchdog.log 2>&1 &   (first)
#   nohup bash scripts/exp/E010_run.sh >> $DATA_ROOT/logs/E010/launch.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache} HF_HUB_OFFLINE=1
E=$DATA_ROOT/logs/E010
Q=$E/queue.txt
: > $Q
for m in qwen7b-instruct E006-S-s0 E006-O-s0 E007-N-s0 qwen3b-instruct; do echo "forks $m" >> $Q; done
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
  local g=$1 m=$3 d=$E/$3 rc t0 t1 why attempt
  local done_f=$d/run.json lg=$d/run.log
  mkdir -p $d
  if [ -f $done_f ]; then log "GPU $g $m: done file exists, skipped"; return; fi
  for attempt in 1 2; do
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$g timeout 8h .venv-verl/bin/python scripts/exp/E010_forks.py --model $m > $lg 2>&1; rc=$?
    t1=$(date +%s)
    why=""
    [ $rc != 0 ] && grep -q "retrieval failed" $lg && why="retrieval error in log"
    restarted_during $t0 $t1 && why="${why:+$why; }retrieval server restarted during the job"
    log "GPU $g $m attempt $attempt exit $rc${why:+ ($why)}"
    if [ -n "$why" ] && [ $attempt = 1 ]; then
      mv $lg ${lg%.log}.attempt1.log; [ -f $done_f ] && mv $done_f ${done_f%.json}.attempt1.json
      log "GPU $g $m: rerunning once"; continue
    fi
    break
  done
}
worker() {
  local g=$1 j
  while true; do
    j=$(flock $Q.lock sh -c "head -n1 $Q; sed -i 1d $Q")
    [ -z "$j" ] && break
    run_job $g $j
  done
}
pgrep -u $USER -f "E010_retrieval_watchdog.sh" > /dev/null || { log "retrieval watchdog not running; start it first"; exit 1; }
log "E010 run: $(wc -l < $Q) jobs queued"
for g in 4 5 6 7; do worker $g & done
wait
log "all jobs done"
.venv-verl/bin/python scripts/exp/E010_tables.py > $E/e010_tables.md 2> $E/tables.log
log "tables exit $?"
touch $E/STOP_WATCHDOG
