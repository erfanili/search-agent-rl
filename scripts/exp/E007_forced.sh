#!/usr/bin/env bash
# E007 Table F (card amendment 2026-11-24): P2 forced 0 / forced 1 search of each step-100 model (E004_eval.py --forced:
# E002 P2-f0 / P2-f1 rollout settings, E001 set, 1,000 q x 5 samples, T=0.7; prefix caching off as all E006/E007 evals).
# Runs whose hf/step_100/LOAD_OK.json is missing are skipped and logged. Shared queue on GPUs 4-7.
# Outputs: $DATA_ROOT/logs/E007/eval/<run>/step100/{P2-f0,P2-f1}/{samples.jsonl,run.json}, forced.log
#   bash scripts/exp/E007_forced.sh [runs...]   (default: E006-S-s0 E006-O-s0 E007-S-s1 E007-S-s2 E007-O-s1 E007-O-s2 E007-N-s0 E007-Sshuf-s0)
set -u
cd "$(dirname "$0")/../.."
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache}
E=$DATA_ROOT/logs/E007/eval
RUNS=${*:-E006-S-s0 E006-O-s0 E007-S-s1 E007-S-s2 E007-O-s1 E007-O-s2 E007-N-s0 E007-Sshuf-s0}
mkdir -p $E
Q=$E/forced_queue.txt
: > $Q
for r in $RUNS; do
  m=$DATA_ROOT/logs/${r:0:4}/$r/hf/step_100
  if [ -f $m/LOAD_OK.json ]; then echo "$r $m" >> $Q; else echo "[$(date '+%F %T')] $r: no confirmed hf/step_100, skipped"; fi
done
worker() {
  local g=$1
  while true; do
    j=$(flock $Q.lock sh -c "head -n1 $Q; sed -i 1d $Q")
    [ -z "$j" ] && break
    set -- $j; r=$1; m=$2; d=$E/$r/step100; mkdir -p $d
    CUDA_VISIBLE_DEVICES=$g timeout 3h .venv-verl/bin/python scripts/exp/E004_eval.py --exp E007 --no-prefix-cache --forced \
      --run $r --step 100 --model-path $m > $d/forced.log 2>&1
    echo "[$(date '+%F %T')] GPU $g $r step100 forced exit $?"
  done
}
for g in 4 5 6 7; do worker $g & done
wait
echo "[$(date '+%F %T')] forced done: $RUNS"
