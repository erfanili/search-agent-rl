#!/usr/bin/env bash
# E011 Decision 4 (Erfan 2026-11-29): layered-sync tests on Qwen2.5-3B-Instruct, GPUs 4-7, from the worktree
# ../sar-layered-sync (agent/layered_sync_test.py, agent/layered_sync_compare.py): FSDP world 4 with vLLM TP=4 and
# TP=1 (dp 4), old (verl) vs layered sync, one fresh torchrun per run, 5 min timeout each. NCCL_P2P_DISABLE=1 as
# scripts/gpus.sh (P2P hangs on this machine; without it the first NCCL collective hung, 2026-11-29).
# Output: $DATA_ROOT/logs/E011/ls_tests/{<mode>_tp<tp>_rank<r>.json, <mode>_tp<tp>.log, compare.md}
set -u
cd "$(dirname "$0")/../.."
REPO=$PWD
WT=$(cd $REPO/../sar-layered-sync && pwd)
export DATA_ROOT=${DATA_ROOT:-/data/erfan/search-agent-rl-data} HF_HOME=${HF_HOME:-/data/erfan/search-agent-rl-data/hf_cache} HF_HUB_OFFLINE=1
O=$DATA_ROOT/logs/E011/ls_tests
mkdir -p $O
log() { echo "[$(date '+%F %T')] $*"; }
{ git -C $WT rev-parse HEAD; echo "repo: $WT (branch $(git -C $WT branch --show-current))"; } > $O/base_commit.txt
git -C $WT diff > $O/code.patch; git -C $WT status > $O/git_status.txt
(cd $WT && tar czf $O/untracked.tgz $(git ls-files --others --exclude-standard | grep -v '^\.venv'))
for tp in 4 1; do
  for mode in old layered; do
    t0=$(date +%s)
    (cd $WT && NCCL_P2P_DISABLE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 CUDA_VISIBLE_DEVICES=4,5,6,7 timeout 300 $REPO/.venv-verl/bin/torchrun --nproc_per_node 4 --master_port 29611 \
        -m agent.layered_sync_test --mode $mode --tp $tp --out $O) > $O/${mode}_tp$tp.log 2>&1
    rc=$?
    log "test $mode tp$tp exit $rc ($(( $(date +%s) - t0 )) s): $(grep -E '^\{' $O/${mode}_tp$tp.log | tr '\n' ' ' | cut -c1-400)"
    pkill -u $USER -f "agent.layered_sync_test" 2>/dev/null; sleep 5
  done
done
(cd $WT && $REPO/.venv-verl/bin/python -m agent.layered_sync_compare $O) > /dev/null 2>> $O/compare.err
log "compare exit $? -> $O/compare.md"
