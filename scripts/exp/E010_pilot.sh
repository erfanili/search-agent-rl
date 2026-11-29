#!/usr/bin/env bash
# E010 pilot (card): 20 questions (E009 pilot_ids.txt) x qwen3b-instruct (GPU 4) and E006-S-s0 (GPU 5), all branches.
# Then E010_tables.py --pilot -> $DATA_ROOT/logs/E010/pilot/e010_tables.md (checks) and e010_examples.md
set -u
cd "$(dirname "$0")/../.."
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache} HF_HUB_OFFLINE=1
P=$DATA_ROOT/logs/E010/pilot
mkdir -p $P/qwen3b-instruct $P/E006-S-s0
log() { echo "[$(date '+%F %T')] $*"; }
PY=.venv-verl/bin/python
( CUDA_VISIBLE_DEVICES=4 $PY scripts/exp/E010_forks.py --model qwen3b-instruct --pilot > $P/qwen3b-instruct/run.log 2>&1; log "qwen3b-instruct exit $?" ) &
( CUDA_VISIBLE_DEVICES=5 $PY scripts/exp/E010_forks.py --model E006-S-s0 --pilot > $P/E006-S-s0/run.log 2>&1; log "E006-S-s0 exit $?" ) &
wait
$PY scripts/exp/E010_tables.py --pilot > $P/e010_tables.md 2> $P/tables.log; log "tables exit $?"
log "pilot done"
