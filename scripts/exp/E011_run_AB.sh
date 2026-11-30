#!/usr/bin/env bash
# E011 Parts A and B (order after Part C: A -> B qwen7b-instruct -> B qwen3b-instruct; reduced pools; Erfan 2026-11-28).
#  0. started by E011_chain.sh after Part C succeeded (Erfan 2026-11-28: order C -> B 7B -> B 3B; reduced pools).
#  A. encode corpus_musique_train with retrieval/encode_corpus.py as the dev corpus (e5-base-v2, searchr1 titles,
#     max length 256; GPU 4), verify, Flat index (retrieval/build_index.py --factory Flat), serve on port 8002
#     (CPU, 8 threads), start E011_retrieval_watchdog.sh (ports 8000, 8002).
#  B. smoke test (E011_partB.py --pilot: 20 rows per source, qwen3b-instruct, GPU 4; code check, not a card pilot),
#     then 8 shards per model on GPUs 4-7 (flock queue): qwen7b-instruct shards, then qwen3b-instruct shards; a shard
#     is rerun once if it failed with "retrieval failed" or a server restart happened while it ran. Then
#     E011_partB_tables.py per model.
#   nohup bash scripts/exp/E011_run_AB.sh >> $DATA_ROOT/logs/E011/launch.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache} HF_HUB_OFFLINE=1
E=$DATA_ROOT/logs/E011
CC=$DATA_ROOT/corpus_musique_train
PY=.venv-verl/bin/python
NS=8
mkdir -p $E
log() { echo "[$(date '+%F %T')] $*"; }
log "start (after Part C, E011_chain.sh)"
log "free disk: $(df -h /data | tail -1 | awk '{print $4}')"
# ---- Part A
if [ ! -f $CC/index_flat/index.faiss ]; then
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=4 .venv/bin/python retrieval/encode_corpus.py encode --input $CC/parquet --out $CC/emb_e5 > $E/encode.log 2>&1 || { log "encode failed"; exit 1; }
  .venv/bin/python retrieval/encode_corpus.py verify --input $CC/parquet --out $CC/emb_e5 >> $E/encode.log 2>&1 || { log "verify failed"; exit 1; }
  t1=$(date +%s)
  .venv/bin/python retrieval/build_index.py --emb-dir $CC/emb_e5 --corpus $CC/parquet --out $CC/index_flat --factory Flat > $E/build_index.log 2>&1 || { log "build_index failed"; exit 1; }
  log "Part A: encode+verify $((t1 - t0)) s, index $(( $(date +%s) - t1 )) s"
fi
mkdir -p $CC/index_flat/logs
if ! curl -s -m 10 http://127.0.0.1:8002/health | grep -q ntotal; then
  nohup ${CMD8002:-.venv/bin/python retrieval/retrieval_server.py --index-dir $CC/index_flat --device cpu --threads 8 --port 8002} >> $CC/index_flat/logs/server.log 2>&1 &   # CMD8002: 2026-11-29 (encoder on GPU 7)
  for i in $(seq 90); do sleep 10; curl -s -m 10 http://127.0.0.1:8002/health | grep -q ntotal && break; done
fi
log "port 8002 health: $(curl -s -m 10 http://127.0.0.1:8002/health)"
pgrep -u $USER -f E011_retrieval_watchdog.sh > /dev/null || nohup bash scripts/exp/E011_retrieval_watchdog.sh >> $E/watchdog.log 2>&1 &
# ---- Part B smoke
mkdir -p $E/pilot/partB/qwen3b-instruct
if [ ! -f $E/pilot/partB/qwen3b-instruct/shard_0.run.json ]; then
  CUDA_VISIBLE_DEVICES=4 $PY scripts/exp/E011_partB.py --model qwen3b-instruct --pilot > $E/pilot/partB/qwen3b-instruct/run.log 2>&1
  rc=$?; log "smoke exit $rc"; [ $rc = 0 ] || exit 1
  $PY scripts/exp/E011_partB_tables.py --model qwen3b-instruct --pilot > /dev/null 2>> $E/pilot/tables.log
fi
# ---- Part B queue
Q=$E/queue.txt; : > $Q
MODELS=${MODELS:-qwen7b-instruct qwen3b-instruct}   # 2026-11-29: MODELS=qwen7b-instruct (Erfan: Part B for 7B now)
for m in $MODELS; do for s in $(seq 0 $((NS - 1))); do echo "$m $s" >> $Q; done; done
restarted_during() {
  python3 - "$1" "$2" "$E/retrieval_restarts.jsonl" <<'PYX'
import json, sys, time, os
a, b, f = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
R = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
t = lambda s: time.mktime(time.strptime(s, "%Y-%m-%d %H:%M:%S"))
sys.exit(0 if any(a <= t(r["detected"]) <= b for r in R) else 1)
PYX
}
run_job() {  # gpu model shard
  local g=$1 m=$2 s=$3 d=$E/partB/$2 rc t0 t1 why attempt
  mkdir -p $d
  [ -f $d/shard_$s.run.json ] && { log "GPU $g $m shard $s: done, skipped"; return; }
  for attempt in 1 2; do
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$g timeout 20h $PY scripts/exp/E011_partB.py --model $m --shard $s --n-shards $NS > $d/shard_$s.log 2>&1; rc=$?
    t1=$(date +%s); why=""
    [ $rc != 0 ] && grep -q "retrieval failed" $d/shard_$s.log && why="retrieval error in log"
    restarted_during $t0 $t1 && why="${why:+$why; }retrieval server restarted during the job"
    log "GPU $g $m shard $s attempt $attempt exit $rc ($((t1 - t0)) s)${why:+ ($why)}"
    if [ -n "$why" ] && [ $attempt = 1 ]; then
      mv $d/shard_$s.log $d/shard_$s.attempt1.log; [ -f $d/shard_$s.run.json ] && mv $d/shard_$s.run.json $d/shard_$s.attempt1.run.json
      [ -f $d/shard_$s.jsonl ] && mv $d/shard_$s.jsonl $d/shard_$s.attempt1.jsonl; continue
    fi
    break
  done
}
worker() { local g=$1 j; while true; do j=$(flock $Q.lock sh -c "head -n1 $Q; sed -i 1d $Q"); [ -z "$j" ] && break; run_job $g $j; done; }
log "Part B: $(wc -l < $Q) shard jobs queued"
WP=""; for g in 4 5 6 7; do worker $g & WP="$WP $!"; done
wait $WP   # 2026-11-29: only the workers (a bare wait also waited on the 8002 server and the watchdog subshell)
for m in $MODELS; do
  $PY scripts/exp/E011_partB_tables.py --model $m > /dev/null 2>> $E/tables.log; log "tables $m exit $?"
done
log "Parts A and B done"
