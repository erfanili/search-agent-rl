#!/usr/bin/env bash
# E011 chain (Erfan 2026-11-28): Part C (E011_partC.sh, waits for E010) -> if it exits 0 (a 7B configuration ran
# 3 steps), Parts A (index + port 8002) and B (E011_run_AB.sh: qwen7b-instruct, then qwen3b-instruct; reduced
# pools). If Part C exits non-zero (7B GRPO infeasible even with LoRA, or another failure), stop and report.
#   nohup bash scripts/exp/E011_chain.sh >> $DATA_ROOT/logs/E011/chain.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data}
log() { echo "[$(date '+%F %T')] $*"; }
mkdir -p $DATA_ROOT/logs/E011/partC
bash scripts/exp/E011_partC.sh >> $DATA_ROOT/logs/E011/partC/launch.log 2>&1
rc=$?
log "Part C exit $rc"
[ $rc = 0 ] || { log "stopping after Part C (no Part B)"; exit $rc; }
pkill -u $USER -f E011_retrieval_watchdog.sh; sleep 2   # restarted by E011_run_AB.sh with ports 8000, 8002
bash scripts/exp/E011_run_AB.sh >> $DATA_ROOT/logs/E011/launch.log 2>&1
log "Parts A and B exit $?"
