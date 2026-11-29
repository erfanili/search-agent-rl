#!/usr/bin/env bash
# E011 Decision 2 (Erfan 2026-11-29): Part A + Part B for qwen7b-instruct only (reduced pools), GPUs 4-7, after the
# attempt-2 pilot chain (E011_partC2.sh) ends. Retrieval encoders on GPU 7 (Decision 1): 8000 (wiki-18) stays as the
# pilots left it (encoder GPU 7, FAISS CPU, max encode batch 64); 8002 (MuSiQue train corpus, built by Part A) is
# started with its encoder on GPU 7 too; 8001 (MuSiQue dev) is not used by Part B and is stopped (frees ~0.4-0.8 GB on
# GPU 7 next to Part B's vLLM at gpu_memory_utilization 0.85). Watchdog: ports 8000 8002 with these GPU-7 commands.
#   nohup bash scripts/exp/E011_partB_7b.sh >> $DATA_ROOT/logs/E011/partB_7b.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
WT=$(cd $REPO/../sar-e011-launcher && pwd)
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache} HF_HUB_OFFLINE=1
E=$DATA_ROOT/logs/E011
log() { echo "[$(date '+%F %T')] $*"; }
log "waiting for the attempt-2 pilot chain"
until grep -q "attempt 2 done" $E/partC2/chain.log 2>/dev/null; do sleep 30; done
while pgrep -u $USER -f "bash scripts/exp/E011_ls_tests[.]sh" > /dev/null; do sleep 30; done   # wait for the layered-sync tests if running
log "pilot chain done: $(grep 'attempt 2 done' $E/partC2/chain.log | tail -1)"
# (Decision 4 tests: run separately before this, scripts/exp/E011_ls_tests.sh)
touch $E/STOP_WATCHDOG
for i in $(seq 20); do pgrep -u $USER -f 'bash scripts/exp/E011_retrieval_watchdog.sh' > /dev/null || break; sleep 3; done
rm -f $E/STOP_WATCHDOG
pids=$(pgrep -u $USER -f "retrieval_server.py .*--port 8001$"); [ -n "$pids" ] && { kill $pids; log "stopped 8001 (not used by Part B)"; }
export CMD8000="env CUDA_VISIBLE_DEVICES=7 $WT/.venv/bin/python $WT/retrieval/retrieval_server.py --index-dir $DATA_ROOT/index_e5_IVF4096_SQ8 --device cuda --nprobe 64 --threads 32 --max-encode-batch 64 --timing-log $E/retrieval_timing_8000_partB.jsonl --port 8000"
export CMD8002="env CUDA_VISIBLE_DEVICES=7 $WT/.venv/bin/python $WT/retrieval/retrieval_server.py --index-dir $DATA_ROOT/corpus_musique_train/index_flat --device cuda --threads 8 --max-encode-batch 64 --timing-log $E/retrieval_timing_8002_partB.jsonl --port 8002"
export PORTS="8000 8002" MODELS=qwen7b-instruct
curl -s -m 10 http://127.0.0.1:8000/health > /dev/null || { log "8000 not answering; starting it"; nohup $CMD8000 >> $DATA_ROOT/index_e5_IVF4096_SQ8/logs/server.log 2>&1 & sleep 60; }
log "8000: $(curl -s -m 10 http://127.0.0.1:8000/health)"
log "GPU 4-7 before Part B: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -i 4,5,6,7 | tr '\n' ' ')"
bash scripts/exp/E011_run_AB.sh >> $E/launch.log 2>&1
log "E011_run_AB.sh exit $?"
