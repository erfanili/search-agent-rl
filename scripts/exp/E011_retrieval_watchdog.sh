#!/usr/bin/env bash
# E011 retrieval watchdog (2026-11-29: CMD8000 / CMD8001 / CMD8002 from the environment override the restart commands,
#   e.g. the GPU-7 encoder servers of Part C attempt 2): copy of E009_retrieval_watchdog.sh with logs under logs/E011; watches wiki-18 (8000) and the MuSiQue train corpus (8002)
# (port 8001); both ports are still watched. Every 30 s each gets one test query (POST /retrieve, top-3) with a 60 s timeout. If it does not answer
# (timeout, connection error, non-200 or malformed reply), the server is killed (the process whose command line has
# "retrieval_server.py ... --port <p>") and restarted with its original command, from the repo, appending to its
# server.log; then /health is polled until it answers (up to 15 min). Each restart is appended to
# $DATA_ROOT/logs/E011/retrieval_restarts.jsonl (port, detection time, reason, restart done time, new pid), which
# E009_run.sh reads to rerun a cell once if a restart happened while it ran.
#   nohup bash scripts/exp/E011_retrieval_watchdog.sh >> $DATA_ROOT/logs/E011/watchdog.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache}
E=$DATA_ROOT/logs/E011
R=$E/retrieval_restarts.jsonl
touch $R
declare -A CMD LOG
CMD[8000]="${CMD8000:-.venv/bin/python retrieval/retrieval_server.py --index-dir $DATA_ROOT/index_e5_IVF4096_SQ8 --device cpu --nprobe 64 --threads 32 --port 8000}"
LOG[8000]=$DATA_ROOT/index_e5_IVF4096_SQ8/logs/server.log
CMD[8001]="${CMD8001:-.venv/bin/python retrieval/retrieval_server.py --index-dir $DATA_ROOT/corpus_musique/index_flat --device cpu --threads 8 --port 8001}"
LOG[8001]=$DATA_ROOT/corpus_musique/index_flat/logs/server.log
CMD[8002]="${CMD8002:-.venv/bin/python retrieval/retrieval_server.py --index-dir $DATA_ROOT/corpus_musique_train/index_flat --device cpu --threads 8 --port 8002}"
LOG[8002]=$DATA_ROOT/corpus_musique_train/index_flat/logs/server.log
log() { echo "[$(date '+%F %T')] $*"; }
probe() {  # port -> 0 ok, else 1; reason in $REASON
  local out code
  out=$(curl -s -m 60 -w '\n%{http_code}' -X POST http://127.0.0.1:$1/retrieve -H 'Content-Type: application/json' \
        -d '{"queries":["capital of France"],"topk":3,"return_scores":false}' 2>&1); code=$?
  if [ $code -ne 0 ]; then REASON="curl exit $code (28 = no answer within 60 s, 7 = connection refused)"; return 1; fi
  if [ "$(echo "$out" | tail -1)" != 200 ]; then REASON="HTTP $(echo "$out" | tail -1)"; return 1; fi
  echo "$out" | head -n -1 | grep -q '"result"' || { REASON="reply without result"; return 1; }
  return 0
}
restart() {  # port, reason
  local p=$1 t0 pids np i
  t0=$(date '+%F %T')
  pids=$(pgrep -u $USER -f "retrieval_server.py .*--port $p\$")
  log "port $p: not answering ($2); killing pid(s) ${pids:-none} and restarting"
  [ -n "$pids" ] && kill $pids 2>/dev/null; sleep 10
  pids=$(pgrep -u $USER -f "retrieval_server.py .*--port $p\$"); [ -n "$pids" ] && kill -9 $pids 2>/dev/null; sleep 5
  echo "[$(date '+%F %T')] restarted by E011_retrieval_watchdog.sh ($2)" >> ${LOG[$p]}
  nohup ${CMD[$p]} >> ${LOG[$p]} 2>&1 &
  np=$!
  for i in $(seq 90); do sleep 10; curl -s -m 10 http://127.0.0.1:$p/health | grep -q ntotal && break; done
  if probe $p; then st=ok; else st="still failing: $REASON"; fi
  log "port $p: restarted, pid $np, $st"
  python3 -c "import json,sys; print(json.dumps({'port': int(sys.argv[1]), 'detected': sys.argv[2], 'reason': sys.argv[3], 'restarted': sys.argv[4], 'pid': int(sys.argv[5]), 'status': sys.argv[6]}))" \
    $p "$t0" "$2" "$(date '+%F %T')" $np "$st" >> $R
}
rm -f $E/STOP_WATCHDOG
PORTS=${PORTS:-8000 8002}   # Part C (before the train corpus exists): PORTS=8000
log "watchdog started: ports $PORTS; probe every 30 s, timeout 60 s"
while true; do
  [ -f $E/STOP_WATCHDOG ] && { log "STOP_WATCHDOG found; exiting"; exit 0; }
  for p in $PORTS; do
    if ! probe $p; then
      r1=$REASON; sleep 5
      probe $p || restart $p "$r1"
    fi
  done
  sleep 30
done
