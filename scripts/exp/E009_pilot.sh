#!/usr/bin/env bash
# E009 pilot (card): 20 questions (7 / 7 / 6 of 2 / 3 / 4 hops) x qwen3b-instruct.
#   GPU 4: Part A (CB, OWN-k, GOLDQ-k, GOLDDOC-k for all k; OWN included to exercise the full Part A code).
#   GPU 5: Part B source rollouts (3 episodes), points (forced answers), hidden states + S5.
# Then E009_pilot_summary.py -> $DATA_ROOT/logs/E009/pilot/summary.md
set -u
cd "$(dirname "$0")/../.."
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache} HF_HUB_OFFLINE=1
P=$DATA_ROOT/logs/E009/pilot
mkdir -p $P/partA/qwen3b-instruct $P/partB/qwen3b-instruct
log() { echo "[$(date '+%F %T')] $*"; }
PY=.venv-verl/bin/python
( CUDA_VISIBLE_DEVICES=4 $PY scripts/exp/E009_partA.py --model qwen3b-instruct --pilot > $P/partA/qwen3b-instruct/run.log 2>&1; log "partA exit $?" ) &
( d=$P/partB/qwen3b-instruct
  CUDA_VISIBLE_DEVICES=5 $PY scripts/exp/E009_rollout.py --model qwen3b-instruct --pilot > $d/rollout.log 2>&1; log "rollout exit $?"
  CUDA_VISIBLE_DEVICES=5 $PY scripts/exp/E009_points.py --model qwen3b-instruct --pilot > $d/points.log 2>&1; log "points exit $?"
  CUDA_VISIBLE_DEVICES=5 $PY scripts/exp/E009_hidden.py --model qwen3b-instruct --pilot > $d/hidden.log 2>&1; log "hidden exit $?" ) &
wait
log "pilot done"
