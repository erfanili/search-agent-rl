#!/usr/bin/env bash
# E008 pilot, rev 2 (Erfan 2026-11-28): 50 MuSiQue questions with fully_retrievable_alias (17 / 17 / 16 of 2 / 3 / 4
# hops, numpy default_rng(0) among the flagged questions; $DATA_ROOT/logs/E008/pilot/ids.txt), closed corpus (8001),
# x {qwen3b-instruct, E006-S-s0, qwen7b-instruct} x {P2, P2-MH}: 6 cells, shared queue on GPUs 4-7.
# Then E008_pilot_summary.py. The rev-1 pilot (wiki-18) is in $DATA_ROOT/logs/E008/pilot_rev1/.
set -u
cd "$(dirname "$0")/../.."
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache}
P=$DATA_ROOT/logs/E008/pilot; mkdir -p $P
Q=$P/queue.txt; : > $Q
for m in qwen7b-instruct qwen3b-instruct E006-S-s0; do for c in P2 P2-MH; do echo "$m $c" >> $Q; done; done
worker() {
  local g=$1 j
  while true; do
    j=$(flock $Q.lock sh -c "head -n1 $Q; sed -i 1d $Q"); [ -z "$j" ] && break
    set -- $j; mkdir -p $P/rollouts/$1/$2
    CUDA_VISIBLE_DEVICES=$g .venv-verl/bin/python scripts/exp/E008_rollout.py --model $1 --cond $2 --pilot > $P/rollouts/$1/$2/run.log 2>&1
    echo "[$(date '+%F %T')] GPU $g $1 $2 exit $?"
  done
}
for g in 4 5 6 7; do worker $g & done
wait
.venv-verl/bin/python scripts/exp/E008_pilot_summary.py | tee $P/summary.md
