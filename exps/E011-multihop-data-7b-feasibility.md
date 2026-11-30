# E011: Multi-hop training data and 7B feasibility (infrastructure)
Question: (a) How many multi-hop training questions are solvable with gold evidence for 3B and 7B, and (b) can 7B GRPO run on our GPUs with the E006 recipe, at what cost, and from what operating point?
Parent: E009, E007

## Part A: training corpus
Build an e5 index over all paragraphs in MuSiQue-Ans TRAIN (deduplicated like the dev corpus), served on port 8002. Report the paragraph count and the overlap with the dev corpus (by title + text). Don't remove overlapping paragraphs; just report them.

## Part B: solvability labels
For each pool, run GOLDDOC at k = n_hops (E009 Part A's procedure), 3 samples, T=0.7, plus a free P2-MH rollout with 3 samples (own queries, train corpus for MuSiQue):
 - MuSiQue-Ans train, all questions (train corpus, port 8002)
 - HotpotQA train, 10k random (seed 0); 2WikiMultiHopQA train, 10k random (seed 0), using each dataset's own gold supporting paragraphs for GOLDDOC (no retrieval needed)
 Models: qwen3b-instruct first, then qwen7b-instruct.
 solvable = ≥1 of 3 GOLDDOC samples correct (strict rule; also store F1).
 Per question, store: solvable, n GOLDDOC correct, n free correct, n_hops, source. Save as data/e011_train_pool_<model>.jsonl.
 Report per model × source × hop count: the solvable rate, the free success rate on solvable questions, and the expected share of GRPO groups (5 rollouts) with mixed rewards, estimated as 1 − p^5 − (1 − p)^5 from each question's free success rate p.

## Part C: 7B single-hop feasibility (pilot only, no full runs)
1. Relabel E004's 8,000-question single-hop pool with qwen7b-instruct (E001 procedure), and build MIX-50-7B the same way as MIX-50 (balanced per source, up to 3,200 rows). Compute sc_agreement for 7B (5 closed-book samples, seed 1).
2. 3 GRPO steps of arm S (E006 recipe, λ = 0.3, strict reward, prefix caching off) from Qwen2.5-7B-Instruct, full fine-tuning with FSDP and offloading. If it OOMs even at MAX_TOKENS_PER_GPU=3072, retry with LoRA (rank 64, alpha 128, all linear layers, lr 1e-5) and say so.
3. Report: memory, step time, the step-1 search share by label under P2, the step-1 total reward by label × search choice (the regime check), parse, truncation and garble per server. Also report the same step-1 numbers under P6 and P2-MH, without training, so we can pick the 7B operating point.
Don't launch full 7B runs. Stop after the pilot and report.

## Order and disk
Part A → Part B (3B, then 7B) → Part C. Check free disk before Part C. 7B checkpoints are large, so save none in the pilot.

## Execution   ← you fill
### Setup (2026-11-28)
- Repo main 320f7a0 with unstaged changes. E011 starts after E010 finishes (Erfan); GPUs 4–7.
- Inputs found:
  - MuSiQue-Ans dev raw is in `$DATA_ROOT/raw/musique_ans_v1.0/`; train raw is not local yet.
  - FlashRAG train splits (`$DATA_ROOT/hf_cache/datasets/RUC-NLPIR___flash_rag_datasets/`): musique 19,938 rows (only the support paragraphs in metadata) and 2wikimultihopqa 15,000 rows (context and supporting facts).
  - HotpotQA distractor train: 90,447 rows (`hf_cache/datasets/hotpotqa___hotpot_qa`).
  - E004 pool and labels: `$DATA_ROOT/verl_data/e004/`. MIX-50 with sc: `verl_data/e005/mix50sc`.
  - Qwen2.5-7B-Instruct is in the HF cache; verl 0.5.0.
- Free disk on /data before the run: 185 GB of 3.6 TB (95% used).

### Decisions (Erfan, 2026-11-28, answers to questions before the run)
1. 2Wiki pool: 10k drawn with default_rng(0) from FlashRAG's 15,000-row train subset, not the full ~167k official train split.
2. GOLDDOC queries: the model writes its own query at every forced search, in all three pools. Only the evidence is gold: the `<information>` block holds hop i's gold paragraph. This differs from E009, where GOLDDOC also replaced the query with the resolved gold sub-question.
3. Free P2-MH rollouts: HotpotQA and 2Wiki retrieve from wiki-18 (port 8000); MuSiQue uses the train corpus (port 8002).

### Part A (2026-11-28)
- MuSiQue-Ans train raw: `musique_ans_v1.0_train.jsonl`, from the HF mirror dgslibisey/MuSiQue at revision c8f4f8c9, the same revision as the dev file. Downloaded anonymously (expired token not sent) to `$DATA_ROOT/raw/musique_ans_v1.0/`. sha256 83a75b1e…490a; 19,938 questions, all answerable.
- Corpus (`scripts/exp/E011_corpus.py`): every paragraph of every train question, deduplicated by (title, text), with doc id in first-occurrence order (as E008_data.py). Output: `$DATA_ROOT/corpus_musique_train/` (parquet, map.jsonl, report.json).
  - 398,724 paragraph slots give 84,559 unique (title, text) paragraphs, under 71,090 unique titles.
  - Overlap with the dev corpus (21,100), by exact (title, text): 3,697 paragraphs. That is 4.4% of the train corpus and 17.5% of the dev corpus.
  - Of 13,672 unique train supporting paragraphs, 965 are in the dev corpus. 4,260 dev titles also occur in train.
  - Nothing removed (card).
- Encoding, index and server: same settings as the dev corpus — `retrieval/encode_corpus.py` (e5-base-v2, "passage: ", searchr1 titles, max length 256), Flat index (`build_index.py --factory Flat`), and `retrieval_server.py --device cpu --threads 8 --port 8002`. Run by `E011_run_AB.sh` once E010 ends.

### Part B setup
- Pools (`scripts/exp/E011_pool_data.py` → `$DATA_ROOT/data/e011_pool.jsonl`, plus report.json):
  - MuSiQue: all 19,938 questions, with 14,376 / 4,387 / 1,175 of 2 / 3 / 4 hops.
  - HotpotQA: 10,000 of 90,447 distractor-train questions (default_rng(0)), all 2-hop.
  - 2Wiki: 10,000 of FlashRAG's 15,000, with 7,891 / 2,109 of 2 / 4 hops.
  - HotpotQA and 2Wiki hops: one per distinct supporting-fact title (E008 rule). Hop i's gold paragraph is the full context paragraph of that title (HotpotQA sentences joined with "", 2Wiki with " ").
  - MuSiQue hops follow question_decomposition order; each hop's gold paragraph is its support paragraph. Answers are answer + answer_aliases.
- Script: `scripts/exp/E011_partB.py`.
  - GOLDDOC: P2, exact:k with k = n_hops, own queries. Hop i's gold paragraph goes in search i's block, cut to 500 tokens as in E009.
  - Free: P2-MH, max:6.
  - Both use 3 samples, T 0.7 and E009 generation settings. Seeds (id, "golddoc" or "free", sample, turn).
  - Scores stored per sample: strict, E001 and token-F1.
- Merge and table: `E011_partB_tables.py` writes `$DATA_ROOT/data/e011_train_pool_<model>.jsonl`.
  - solvable = at least 1 of 3 GOLDDOC samples strict-correct.
  - Mixed-group share = mean of 1 − p^5 − (1 − p)^5, with p = n_free_correct / 3. Reported on solvable questions and on all questions.
- Orchestration: `scripts/exp/E011_run_AB.sh`.
  - A smoke test first (20 rows per source, qwen3b-instruct). This is a code check, not a card pilot.
  - Then 8 shards per model on GPUs 4–7, in one queue: all qwen3b-instruct shards, then all qwen7b-instruct shards. The last 3B shards and the first 7B shards overlap in time.
  - A shard is rerun once after a retrieval error or a server restart. Watchdog: `E011_retrieval_watchdog.sh` (ports 8000, 8002).
- Cost estimate, from E009 Part A throughput (3B about 1.5 episodes/s per GPU, 7B about 0.9): 39,938 questions × 6 episodes ≈ 240k episodes per model. That is about 11 h for 3B and about 19 h for 7B on 4 GPUs.
- Started 2026-11-28 16:14:40 (`launch.log`); waiting for E010.

### Order change (Erfan, 2026-11-28 ~16:35)
- New order:
  1. Part C first, right after E010.
  2. Then Part B for qwen7b-instruct, on reduced pools.
  3. Then Part B for qwen3b-instruct, last.
- If Part C shows 7B GRPO is infeasible even with LoRA, stop after Part C and report before running any Part B.
- The waiting `E011_run_AB.sh` launcher was stopped before it did anything. Part A's corpus build (CPU) was already done; encoding, index and server for port 8002 will run before Part B.
- The reduced-pool spec ("as in my last message") did not arrive with this message. Erfan re-sent it later; see below.

### Part C setup
- Hardware: GPUs 4–7 are RTX A5000s with 24 GB each; host RAM is 503 GB.
- Data (`scripts/exp/E011_partC_data.py`):
  - label: E004_build_data label with Qwen2.5-7B-Instruct on the 8,000-question E004 pool.
  - mix: MIX-50 rules → `verl_data/e011/e011_train_mix50_7b.jsonl`.
  - sc: E005_sc gen with 7B, seed 1.
  - data: parquets `verl_data/e011/mix50sc7b_{P2,P6,P2-MH}` (same rows, three prompt texts).
- Pilot (`scripts/exp/E011_partC.sh`, waiting for E010 since 16:40:56):
  - 3 GRPO steps of arm S with the E006_train.sh settings, model Qwen2.5-7B-Instruct, full fine-tuning (FSDP with param, optimizer and ref offload, as in the launcher), no checkpoint. Run from the main repo; `train_grpo_3b.sh`, `agent/` and `configs/agent_loop.yaml` are identical to the E006 worktree.
  - MAX_TOKENS_PER_GPU starts at 4608 (E006); after a CUDA OOM it goes to 3072 (card).
  - Implementation choice: if vLLM cannot fit its KV cache at VLLM_MEM 0.7 (7B weights are about 15 GB of the 24 GB), the same attempt is retried once at 0.85.
  - If 3072 OOMs: LoRA (rank 64, alpha 128, all-linear, lr 1e-5) through `EXTRA_ARGS`. This needs the shared-code branch `feat/e011-launcher-extra` (worktree `../sar-e011-launcher`) merged. Without the merge, the script stops and reports.
  - Then P6 and P2-MH: 1-step runs (no checkpoint) with the configuration that worked. Implementation choice: the step-1 numbers are taken from a 1-step run, which does one update but saves nothing.
  - Per run: `E006_pilot_summary.py` → `summary.md` (memory, step time, search share by label, regime table, parse, truncation, garble per server).
- Implementation choice: with TOTAL_STEPS = 3, verl's warmup is int(0.06 × 3) = 0 steps, so steps 1–3 run at the full lr. In the 100-step E006 runs, warmup was 6 steps.
- Shared-code change, not merged: `feat/e011-launcher-extra` in `../sar-e011-launcher`, 1 file (`scripts/train_grpo_3b.sh`). It adds `ROLLOUT_TP` (default 1) and `EXTRA_ARGS` (extra Hydra overrides, default none), and logs both in config.txt. With the defaults, behavior is unchanged.
### Reduced pools, LoRA path and step-1 runs (Erfan, 2026-11-28 ~16:45)
- Reduced Part B pools (`scripts/exp/E011_pool_reduced.py` → `$DATA_ROOT/data/e011_pool_reduced.jsonl`; `E011_partB.py` now reads this file), 20,562 questions in all:
  - MuSiQue: all 4,387 3-hop and 1,175 4-hop questions, plus 5,000 of the 14,376 2-hop (default_rng(0)) = 10,562.
  - HotpotQA: 5,000 of 90,447 (default_rng(0)).
  - 2Wiki: 5,000 of FlashRAG's 15,000, keeping its 2/4-hop mix (11,830 / 3,170). Implementation choice: a stratified draw, round(5000 × share) per hop count, default_rng(0) → 3,943 / 1,057.
  - The full pool file `e011_pool.jsonl` is kept but not used.
- Order after Part C: qwen7b-instruct first, then qwen3b-instruct (`E011_run_AB.sh` queue). Cost estimate: about 123k episodes per model, so roughly 10 h for 7B and 6 h for 3B on 4 GPUs.
- LoRA: no merge. If full fine-tuning OOMs at 3072, the LoRA retry runs from the worktree `../sar-e011-launcher` (feat/e011-launcher-extra). Its `.venv` and `.venv-verl` are symlinks to the main repo's, as in `../sar-alias-reward`. Each run directory gets base_commit.txt (commit, repo, branch), code.patch and git_status.txt of the repo it ran from. Full-FT runs record the main repo's.
- 1-step P6 / P2-MH runs accepted. Step-1 rollouts are generated before the update. The missing warmup is accepted for the pilot.
- Chain: `scripts/exp/E011_chain.sh`, started at 16:44:15 after the earlier Part C launcher was stopped while still waiting. It runs:
  1. `E011_partC.sh`, which waits for E010.
  2. Only if Part C exits 0: `E011_run_AB.sh` (Part A index and port 8002, smoke test, Part B 7B then 3B).
  3. Otherwise it stops after Part C, with no Part B.

## Result      ← you fill (facts only)

### Part C, attempt log (facts)

- Data stages: label done 17:22, mix 17:22, sc 17:30, data 17:30.
- `E011-7B-S-full-T4608-m0.7` (full fine-tuning, MAX_TOKENS_PER_GPU 4608, VLLM_MEM 0.7): `RuntimeError: CUDA Error: out of memory at /workspace/csrc/cumem_allocator.cpp:62` in vLLM `wake_up(tags=["weights"])` at 17:36, before step 1 completed. The job did not exit (GPUs 4–7 held at 24.2 GB, 0% utilisation) until Claude killed it at ~19:02. Classified as OOM.
- Deviation, script fix: the OOM match in `E011_partC.sh` did not cover the string `CUDA Error: out of memory` (it would have been classified `other`, stopping the chain). Added that string, plus a stall guard that kills an attempt when train.log contains an OOM / KV-cache error and has not grown for 5 minutes. The chain was relaunched at ~19:02 with `TS=3072`, so T4608 was not rerun; next attempts: T3072 full fine-tuning, then LoRA from the worktree if OOM.
- `E011-7B-S-full-T3072-m0.7` (full fine-tuning, MAX_TOKENS_PER_GPU 3072, VLLM_MEM 0.7): the same `CUDA Error: out of memory` in vLLM `wake_up(tags=["weights"])` before step 1. The stall guard killed it at ~19:12. Classified as OOM.
- `E011-7B-S-lora-T3072-m0.7` (first try, 2026-11-28 19:12): it never started. The launcher refused because `ray::` worker processes from the killed run were still present 5 s after `pkill`. Part C exited 2 at 19:13, so no LoRA result came from this try. Launcher message saved at `logs/E011/partC/lora-T3072-m0.7.refused-2026-11-28.log`.
- Deviation: the `partC/launch.log` lines from the 19:02 relaunch were lost because Claude's `sed -i` on that file replaced its inode while the script was writing to it. The events above were rebuilt from the run directories.
- Deviation, script fix (2026-11-29): `clean_ray` now waits up to 120 s for `ray::` processes to exit, then runs `ray stop --force`. With `SKIP_FULL=1`, the full-fine-tuning attempts are skipped. Relaunched at 09:02 on 2026-11-29 with LoRA only (rank 64, alpha 128, all-linear, lr 1e-5, T3072, VLLM_MEM 0.7, then 0.85 if the KV cache doesn't fit), from `../sar-e011-launcher`.
- Free disk on /data at the relaunch: 127 GB (97% used), down from 185 GB at 17:02 on 2026-11-28. Ray's `file_system_monitor` logged a warning about it.
- `E011-7B-S-lora-T3072-m0.7` (2026-11-29 09:02; LoRA rank 64, alpha 128, all-linear, lr 1e-5, MAX_TOKENS_PER_GPU 3072, VLLM_MEM 0.7, from `../sar-e011-launcher`): `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 890.00 MiB ... 23.67 GiB total, 666.94 MiB free, this process has 22.94 GiB in use`. It failed in FSDP `_unshard_params` (summoning the full parameters to sync weights to vLLM), before step 1 completed (`Training Progress 0/3`). Classified as OOM, so no VLLM_MEM 0.85 retry (that retry runs only on a KV-cache error, per the plan). No 7B configuration completed 3 steps, so under Erfan's rule Part C stops and Part B does not run.
- After the LoRA OOM the job hung, like T4608, because the stall guard checked only `train.log` and this error appeared only in `launch.log`. Claude killed the trainer at ~09:14. The script then classified the run as OOM. Part C logged "no 7B configuration completed 3 steps; stopping" and exited 2 at 09:14:59. The chain stopped before Part A and Part B. GPUs 4–7 were free (13 MiB each).
- Script fix: the stall guard now checks both `train.log` and `launch.log`.

## Part C, attempt 2 (card from Erfan, 2026-11-29, verbatim)

7B feasibility, attempt 2 (E011 Part C). Run each pilot (3 GRPO steps of arm S, no checkpoints) in order, stopping at the first that completes all 3 steps:

1. LoRA r32, alpha 64, all-linear, lr 1e-5, ROLLOUT_TP=4, vLLM gpu_memory_utilization 0.5, enforce_eager=True, gradient checkpointing on, actor param and optimizer offload on, LoRA layered summon on (actor_rollout_ref.rollout.layered_summon=True or this verl version's equivalent), reference = base model without the adapter (no separate ref model), MAX_TOKENS_PER_GPU=3072.
2. Same, with ROLLOUT_TP=2 if TP=4 fails for a reason other than OOM (e.g. head-count divisibility).
3. Full fine-tuning with ROLLOUT_TP=4, gpu_memory_utilization 0.4, enforce_eager, gradient checkpointing, param + optimizer + reference offload. Check free CPU RAM first (it needs roughly 85 GB for the optimizer states) and skip it if there isn't enough.

Before starting: confirm with nvidia-smi that GPUs 4–7 are empty and that no retrieval index is loaded on them. Record per-GPU peak memory at each phase (generation, log-prob, update, weight sync).
For each pilot: report step time, the peak memory per phase, the step-1 search share by label, the regime table, parse, truncation and garble per server. Run from the worktree (base commit + code.patch saved, as before).
Also fix the chain so it can't hang: on any CUDA OOM or Python exception in either log, kill the run within 2 minutes and move to the next pilot.
Retrieval placement for the 7B pilots: put both retrieval servers' query encoders (e5, fp16) on GPU 7 only, with a fixed max encode batch (e.g. 64). Keep the wiki-18 FAISS index on CPU; the MuSiQue closed-corpus indexes (dev and train) can stay on CPU too, or go on GPU 7 if their memory is under 0.5 GB. Measure the retrieval servers' GPU 7 memory at idle and under load, and report it. Set vLLM gpu_memory_utilization so GPU 7's total (vLLM + training + retrieval) stays under about 22 GB at peak. If the pilot OOMs only on GPU 7, report that, and move the encoder to CPU before trying anything else.
Decisions:

1. Retrieval encoders stay on GPU 7 for now.
2. Start E011 Part B for qwen7b-instruct now (inference only, reduced pools, as specified), on GPUs 4–7. It doesn't depend on training fitting.
3. In parallel, implement option 1: a layer-by-layer full-weight sync for the FSDP → vLLM update (gather one decoder layer's full parameters, push them to vLLM via load_weights for that layer's names, free, repeat; embeddings and lm_head separately). Put it in agent/ as a subclass or override of the sharding manager, not an edit to verl; enable it with a setting (e.g. LAYERED_SYNC=1). Work in a worktree.
4. Required tests before any pilot:
a. Correctness: on 3B (which fits either way), compare after one sync: per-parameter checksums of vLLM's weights against the trainer's full weights, and the greedy generation plus per-token log-probs on 10 prompts, for the old sync vs the layered sync. They must match (log-probs within bf16 noise).
b. Memory: on 3B, peak memory during the sync, old vs layered.
5. If both pass, rerun pilot P3 (7B full fine-tuning, TP=4) with LAYERED_SYNC=1, after Part B finishes or by pausing it. Report per-phase peaks, step time split (generation / log-prob / update) and the usual step-1 tables.
Don't commit anything; report the diff for my review.

### Attempt 2: setup (Claude)

- A session opened by mistake ran an earlier copy of this card the same morning (09:35–10:00). Erfan had all of its work deleted (2026-11-29, ~10:05). This run starts from scratch.
- Order: the attempt-2 pilots, then Decisions 2–5.
- Scripts: `scripts/exp/E011_partC2.sh` (chain), `E011_partC2_summary.py` (memory by phase, step-time split, retrieval timing), `E011_retrieval_load.py` (GPU-7 retrieval memory at idle and under load). `E006_pilot_summary.py` writes the step-1 tables.
- Worktree `../sar-e011-launcher` adds `--max-encode-batch` and `--timing-log` to `retrieval/retrieval_server.py`. `E011_retrieval_watchdog.sh` now reads its restart commands from CMD8000 / CMD8001 / CMD8002 in the environment.
- LoRA: `layered_summon=True` needs `rollout.load_format=safetensors` in verl 0.5.0 (commit 8fdc4d3f). It raises an error unless the base model is preloaded in vLLM. With `lora_rank > 0`, verl computes the reference log-probs with the actor's adapter disabled (`ref_in_actor`), so there is no separate ref model.
- MuSiQue Flat indexes stay on CPU (the card allows either).
- Phase windows for memory are rebuilt from verl's per-step timings and the arrival time of each step line. The sync estimate is gen − (slowest sample's generation + tool-call time), which also includes vLLM sleep.
- Fail-fast: the logs are checked every 10 s, and a run is killed 60 s after the first OOM or traceback line, so within about 70 s. In 12 healthy E006/E007 train logs there were 0 traceback lines.

### Attempt 2: execution (facts)

- Preflight at 10:17: GPUs 4–7 at 13 MiB each. Retrieval servers 8000 and 8001 on CPU. MemAvailable 400 GB. Free disk 127 GB.
- Retrieval on GPU 7 (worktree server, e5 fp16, `--max-encode-batch 64`, FAISS on CPU):
  - Idle: 476 MiB (8000) and 430 MiB (8001).
  - Under load (per port: 16 threads × 8 requests × 64 queries plus 2 requests × 512 queries, both ports at once, 73 s): peaks of 848 and 828 MiB. File: `logs/E011/partC2/retrieval_mem.json`.
- Pilots (`logs/E011/partC2/<run>/`: summary_c2.md, mem.csv, procs.csv):

| Pilot | Run | Result | Steps | Peak MiB, GPUs 4 / 5 / 6 / 7 |
|---|---|---|---|---|
| P1 | E011-7B-S-P1-lora-tp4 (10:19–10:22, 190 s) | `AttributeError: 'Worker' object has no attribute 'llm_engine'` at `fsdp_vllm.py:294 update_params` (`inference_engine.llm_engine.add_lora`) during the first wake_up / weight sync, all ranks | 0 | 22,432 / 20,272 / 20,272 / 21,953 |
| P2 | E011-7B-S-P2-lora-tp2 (10:22–10:25, 200 s) | same AttributeError | 0 | 22,432 / 20,272 / 20,272 / 21,953 |
| P3 | E011-7B-S-P3-full-tp4 (10:26–10:29, 191 s; MemAvailable 397 GB) | `CUDA Error: out of memory` at `cumem_allocator.cpp:62` in vLLM `wake_up(tags=["weights"])` (`fsdp_vllm.py:212`), first weight sync; OOM lines name GPUs 5 and 7, plus "repeated" lines | 0 | 24,216 / 24,218 / 24,218 / 24,193 |

- P3 memory on GPU 4, in s from the sampler start: 8,610 at 69 s; 14,114 at 75 s; 23,480 at 78 s; OOM; then 402 at 84 s (after the kill). On GPUs 5–7 memory went from 7.5 GB to 20.2 GB (GPU 7: 21.9 GB) at 75 s.
- No pilot reached generation, so there are no per-phase peaks (generation / log-prob / update), step times or step-1 tables for any pilot.
- Fail-fast: each run was killed 60 s after its first error line. The OOM was not GPU-7-only, so the encoders stayed on GPU 7.

### Decisions 3–4: layered sync and tests (facts)

- Code: worktree `../sar-layered-sync` (branch `feat/layered-sync`, base 320f7a0, unmerged). Files: `agent/layered_sync.py` (subclass of verl's `FSDPVLLMShardingManager`, overriding `__enter__`), `agent/main_ppo_ls.py` (Ray `worker_process_setup_hook` that installs the subclass in every worker process; verl is not edited), `scripts/train_grpo_3b.sh` (`LAYERED_SYNC=1` selects `agent.main_ppo_ls`; this file also carries the e011-launcher changes ROLLOUT_TP / EXTRA_ARGS, as does the retrieval_server.py max-encode-batch change).
- Test: `agent/layered_sync_test.py`, `agent/layered_sync_compare.py`, run by `scripts/exp/E011_ls_tests.sh`. Setup: Qwen2.5-3B-Instruct, FSDP1 world 4 (verl wrap policy, fp32 master, bf16 mixed precision, param offload), vLLM external_launcher with dummy initial weights, enforce_eager, util 0.4. One sync per fresh torchrun. GPUs 4–7, 10:51–10:59. Outputs: `logs/E011/ls_tests/`.
- Test deviations:
  - `NCCL_P2P_DISABLE=1` (as `scripts/gpus.sh`). Without it the first NCCL collective hung: the first TP=4 try timed out after 10 min, and a TP=1 try hung in `dist.barrier`.
  - Every run exits 1 at teardown with a `c10::Error`, after its JSON is written.
  - Three earlier tries at 10:29–10:30 failed on an ImportError in the test (`get_sharding_strategy` is in `verl.workers.fsdp_workers`); fixed.

| Check (3B) | TP=4 | TP=1 (dp 4) |
|---|---|---|
| vLLM parameter sha256, old vs layered, per rank | 254/254 equal on all 4 ranks | 254/254 equal on all 4 ranks |
| greedy generation, 10 prompts × 64 tokens: token ids equal | 10/10 | 10/10 |
| max \|log-prob old − layered\| | 0.0 | 0.0 |
| trainer full weights (bf16) vs vLLM, rank 0 | n/a | old 254/254, layered 254/254 equal (trainer `lm_head.weight` is tied to the embedding) |

| Sync memory and time (3B) | TP=4 old | TP=4 layered | TP=1 old | TP=1 layered |
|---|---|---|---|---|
| torch max_memory_allocated per rank (MiB) | 14,558–14,559 | 7,650 | 14,820 | 7,695 |
| sampled device peak, rank 0 (MiB; sampler every 2 ms) | 11,042 | 6,626 | 15,500 | 7,962 |
| sync s, rank 0 | 7.22 | 3.03 | 5.04 | 3.09 |

- The sampled device peak is below torch max_memory_allocated in the TP=4 runs, so the 2 ms sampler missed short peaks there.

### Decision 5 (Erfan 2026-11-29, ~11:20): pause Part B, run 7B P3 with LAYERED_SYNC=1, then resume Part B

Erfan's request: "Pause Part B at the next shard boundary (finish the shards in progress; don't lose work), run Decision 5 now: 7B P3 (full fine-tuning, TP=4, VLLM_MEM 0.4, param + optimizer + ref offload) with LAYERED_SYNC=1, 3 steps. Report per-phase peaks, step time split (generation / log-prob / update), retrieval time per step and the step-1 tables. If it OOMs, try once with VLLM_MEM 0.3 and report where it failed. Then resume Part B from where it stopped."

- Part B qwen7b-instruct: 8 shards, 4 at a time. Shards 0–3 have been running since 11:04. At 11:21 the 4 pending jobs (shards 4–7) were moved from `logs/E011/queue.txt` to `queue.paused.txt`, so each GPU worker exits after its current shard.
- When the workers exit, E011_run_AB.sh writes `partB_table.md` and `data/e011_train_pool_qwen7b-instruct.jsonl` from the 4 finished shards. These are interim files and the resumed run overwrites them.
- `scripts/exp/E011_partC3.sh` (started 11:22) does the following:
  1. Waits for E011_run_AB.sh to exit.
  2. Keeps 8000 with its encoder on GPU 7 and stops 8002, which training does not use.
  3. Runs `E011-7B-S-P3-full-tp4-ls`: the attempt-2 P3 config with `LAYERED_SYNC=1`, from `../sar-layered-sync`, with a per-sync log at `<run>/layered_sync.jsonl`.
  4. On OOM, runs `-ls-m0.3` once with VLLM_MEM 0.3.
  5. Then restarts `E011_partB_7b.sh`. It re-queues all 8 shards, skips shards that have a `run.json`, and restarts 8002 on GPU 7.
- `E011_partC2_summary.py` now also reports retrieval requests, queries and encode / search seconds per step within each step's generation window.
- Part B qwen7b-instruct shards 0–3 all exited 0:

| shard | GPU | finished | wall |
|---|---|---|---|
| 0 | 5 | 15:07:42 | 14,575 s |
| 3 | 4 | 15:10:40 | 14,753 s |
| 1 | 6 | 15:16:11 | 15,084 s |
| 2 | 7 | 15:22:47 | 15,480 s |

- E011_run_AB.sh then did not exit, and GPUs 4–7 sat idle from 15:22 to 15:36.
  - Cause: its bare `wait` also waited for two other background children: the subshell that started the retrieval watchdog, and the port-8002 server.
  - Claude killed that subshell (the watchdog kept running) and the 8002 server, which Decision 5 stops anyway. run_AB then wrote the interim tables (4 of 8 shards) and exited at 15:36:33.
  - Script fix: `wait $WP` now waits only for the 4 GPU workers.
- Decision 5 started at 15:36:56.

### Decision 5: execution and result (facts)

- Try 1, `E011-7B-S-P3-full-tp4-ls-try1` (15:38–15:39, 61 s): NCCL `Duplicate GPU detected : rank 0 and rank 1 both on CUDA device` in `ref_init_model`. Cause: the Ray worker_process_setup_hook imported `agent.layered_sync`, which imports vllm and initialises CUDA before Ray sets each actor's CUDA_VISIBLE_DEVICES. The 3B tests built the sharding manager directly, so they did not cover this path.
  - Fix (worktree `../sar-layered-sync`, uncommitted, after Erfan's merge df09c13): `agent/layered_sync_hook.py`. The hook imports nothing at hook time and swaps the class via a post-import hook when `verl.workers.sharding_manager.fsdp_vllm` is first imported. `agent/main_ppo_ls.py` now points at it. CPU check: no torch or vllm at hook time, and the patched class is used.
  - The automatic Part B resume (15:39:27, shards 4–7) was stopped 30 s after start, while models were loading. Logs kept as `partB/qwen7b-instruct/shard_{4..7}.aborted-1539.log`.
- Runs (base df09c13 plus code.patch, from `../sar-layered-sync`; full fine-tuning, TP=4, MAX_TOKENS_PER_GPU 3072, enforce_eager, param + optimizer + ref offload, `LAYERED_SYNC=1`):

| | `E011-7B-S-P3-full-tp4-ls` (VLLM_MEM 0.4) | `E011-7B-S-P3-full-tp4-ls-m0.3` (VLLM_MEM 0.3) |
|---|---|---|
| wall until exit | 290 s (15:41–15:46) | 370 s (15:47–15:52) |
| layered sync (per rank) | 5.9–6.1 s; 29 FSDP units, 339 tensors; torch max allocated 12.43 GiB | 5.7 s; 29 units, 339 tensors; 10.06 GiB |
| step-1 generation | done (320 episodes) | done (320 episodes) |
| failure | `torch.OutOfMemoryError` in `update_actor` → `dp_actor.update_policy` (line 470) → `backward` | `torch.OutOfMemoryError` in `update_actor` → `dp_actor.update_policy` (line 482) → `_optimizer_step` (line 287), "Tried to allocate 224 MiB, 76 MiB free" |
| verl step lines | 0 (the step never completed, so verl's timing_s split was never logged) | 0 |

- Peak MiB per GPU (4 / 5 / 6 / 7) by phase. Windows were read from the 1 s nvidia-smi trace (GPU 4 memory and utilisation transitions), so the boundaries are approximate:

| phase | VLLM_MEM 0.4: window (s from start), peak | VLLM_MEM 0.3: window, peak |
|---|---|---|
| init and vLLM profiling (before sync) | 0–127: 23,642 / 20,194 / 20,192 / 20,677 | 0–125: 23,492 / 20,194 / 20,194 / 20,969 |
| weight sync (layered) | 127–133: 9,674 / 9,674 / 9,674 / 10,159 | 125–131: 9,674 / 9,674 / 9,674 / 10,449 |
| generation (~54 s / ~52 s) | 133–187: 10,332 / 10,332 / 10,332 / 11,107 | 131–183: 6,420 / 6,420 / 6,420 / 7,195 |
| old log-prob (~27 s / ~25 s) | 188–215: 20,330 / 16,896 / 16,864 / 17,667 | 183–208: 16,698 / 16,706 / 16,702 / 17,513 |
| ref log-prob (~25 s / ~26 s) | 229–254: 13,342 / 9,860 / 9,836 / 10,631 | 217–243: 16,798 / 15,786 / 15,892 / 16,599 |
| update, until OOM | 254–~290: 23,976 / 24,176 / 24,116 / 23,731 | 243–~368: 24,226 / 24,038 / 24,210 / 24,175 |

- GPU 7 includes the 8000 encoder: 772 MiB peak in both runs.
- Retrieval during step 1 (port 8000, wiki-18; encoder on GPU 7, FAISS on CPU): 74 requests / 74 queries (0.4 run) with mean encode 89.0 ms and mean search 274.5 ms per request; 72 requests / 72 queries (0.3 run) with 23.5 ms and 268.0 ms.
- Step-1 tables (`summary.md`; reward logged at generation, before the failed update):

| | VLLM_MEM 0.4 | VLLM_MEM 0.3 |
|---|---|---|
| P(≥1 search): all / knowable / unknowable | 0.175 / 0.104 / 0.221 | 0.163 / 0.064 / 0.226 |
| mean total reward: all / knowable / unknowable | 0.553 / 0.992 / 0.272 | 0.581 / 1.037 / 0.289 |
| regime, knowable: total reward with 0 searches (n) / ≥1 search (n) | 1.016 (112) / 0.785 (13) | 1.042 (117) / 0.973 (8) |
| regime, unknowable: 0 searches (n) / ≥1 search (n) | 0.162 (152) / 0.660 (43) | 0.160 (151) / 0.730 (44) |
| parse rate; finish reasons | 1.000; answer 320 | 1.000; answer 320 |
| truncation (clip ratio) | not logged (no verl step line) | not logged |
| garbled, by server | 0 / 320 (server 0) | 0 / 320 (server 0) |
| groups with mixed search | 23/64 | 22/64 |

- Both runs set E005/E006's flag "step-1 executed-search share outside 0.3–0.7" (0.175 and 0.163).
- Part B resumed at 15:53:05 (E011_partB_7b.sh; shards 4–7).

### Part B, qwen7b-instruct: execution and result (facts)

- Runs: Part A at 10:59–11:00 (encode and verify 57 s, Flat index 1 s; port 8002 serving 84,559 passages, e5 encoder on GPU 7). 3B smoke test passed at 11:04 (exit 0). Shards 0–3 ran 11:04–15:22; Part B was paused (Decision 5) and resumed with shards 4–7 at 15:53–20:07. All 8 shards exited 0 on attempt 1.
  - Shard wall times: 14,566 / 15,076 / 15,472 / 14,745 / 14,855 / 15,120 / 14,626 / 15,212 s.
  - 2,570–2,571 questions per shard.
- Retrieval: 8000 (wiki-18) and 8002 (MuSiQue train) with e5 encoders on GPU 7 and FAISS on CPU. GPU 7 total was 21.1–21.2 GB during the shards.
  - One watchdog restart of 8002, at 15:36:51–15:37:17 (connection refused). That was right after Claude stopped 8002 to unblock run_AB, between shard rounds, with no shard running.
- Provenance: each shard writes `git_commit` to its run.json at the end, not the start. Shards 0–3 recorded c6a9995 with 0 dirty files; shards 4–7 recorded c6a9995 with 2 dirty files (the E011_run_AB.sh wait fix and this card). E011_partB.py is the same at both points.
- Outputs:
  - `$DATA_ROOT/data/e011_train_pool_qwen7b-instruct.jsonl` (card path `data/e011_train_pool_qwen7b-instruct.jsonl`): 20,562 rows, written at 20:07.
  - `logs/E011/partB/qwen7b-instruct/{shard_*.jsonl, shard_*.run.json, partB_table.md}`.
  - The interim 4-shard versions of both files (15:36) were overwritten.

20562 questions; GOLDDOC k = n_hops (P2, own queries) and free P2-MH, 3 samples each; strict rule; mean ± SE (%).

| source | hops | n | solvable | free success on solvable | mixed-group share (solvable) | mixed-group share (all) | GOLDDOC parse | free parse | free mean searches |
|---|---|---|---|---|---|---|---|---|---|
| musique | 2 | 5000 | 61.7 ± 0.7 | 31.7 ± 0.7 | 25.8 ± 0.7 | 19.6 ± 0.5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.86 |
| musique | 3 | 4387 | 45.6 ± 0.8 | 30.2 ± 0.9 | 25.5 ± 0.9 | 16.4 ± 0.5 | 100.0 ± 0.0 | 99.9 ± 0.0 | 1.14 |
| musique | 4 | 1175 | 40.9 ± 1.4 | 31.3 ± 1.7 | 29.7 ± 1.9 | 18.0 ± 1.0 | 99.7 ± 0.1 | 99.8 ± 0.1 | 1.07 |
| musique | all | 10562 | 52.7 ± 0.5 | 31.1 ± 0.5 | 26.0 ± 0.5 | 18.1 ± 0.3 | 100.0 ± 0.0 | 99.9 ± 0.0 | 1.00 |
| hotpotqa | 2 | 5000 | 78.9 ± 0.6 | 41.2 ± 0.7 | 21.4 ± 0.6 | 18.6 ± 0.5 | 100.0 ± 0.0 | 99.4 ± 0.1 | 0.68 |
| hotpotqa | all | 5000 | 78.9 ± 0.6 | 41.2 ± 0.7 | 21.4 ± 0.6 | 18.6 ± 0.5 | 100.0 ± 0.0 | 99.4 ± 0.1 | 0.68 |
| 2wiki | 2 | 3943 | 85.2 ± 0.6 | 35.8 ± 0.7 | 20.5 ± 0.6 | 19.2 ± 0.6 | 100.0 ± 0.0 | 99.1 ± 0.1 | 1.03 |
| 2wiki | 4 | 1057 | 91.8 ± 0.8 | 58.8 ± 1.2 | 39.3 ± 1.4 | 39.1 ± 1.3 | 100.0 ± 0.0 | 98.5 ± 0.2 | 2.12 |
| 2wiki | all | 5000 | 86.6 ± 0.5 | 40.9 ± 0.6 | 24.7 ± 0.6 | 23.4 ± 0.5 | 100.0 ± 0.0 | 98.9 ± 0.1 | 1.26 |
| all | 2 | 13943 | 74.5 ± 0.4 | 36.6 ± 0.4 | 22.4 ± 0.4 | 19.1 ± 0.3 | 100.0 ± 0.0 | 99.5 ± 0.0 | 0.85 |
| all | 3 | 4387 | 45.6 ± 0.8 | 30.2 ± 0.9 | 25.5 ± 0.9 | 16.4 ± 0.5 | 100.0 ± 0.0 | 99.9 ± 0.0 | 1.14 |
| all | 4 | 2232 | 65.0 ± 1.0 | 49.7 ± 1.0 | 36.1 ± 1.1 | 28.0 ± 0.9 | 99.9 ± 0.0 | 99.1 ± 0.1 | 1.56 |
| all | all | 20562 | 67.3 ± 0.3 | 37.0 ± 0.4 | 24.3 ± 0.3 | 19.5 ± 0.3 | 100.0 ± 0.0 | 99.6 ± 0.0 | 0.99 |

### Part B, qwen3b-instruct (Erfan 2026-11-29 ~21:50)

Erfan's instructions: keep retrieval encoders 8000/8002 and the watchdog up; run Part B for qwen3b-instruct now on GPUs 4–7, with reduced pools as in the earlier order and the same table format as the 7B run; no 7B training or LoRA work until after Erfan's advisor meeting (2026-11-30); when Part B finishes, add a 3B vs 7B comparison table (solvable, free success on solvable, mixed-group share, free mean searches, by source × hops); no commits.

- Launched 21:53:06: `MODELS=qwen3b-instruct nohup bash scripts/exp/E011_run_AB.sh >> $DATA_ROOT/logs/E011/launch.log` (pid 2738523), at commit c6a9995. Dirty files: this card, and the `wait $WP` fix in E011_run_AB.sh.
- 8 shards of `$DATA_ROOT/data/e011_pool_reduced.jsonl` (20,562 rows, the same pool as the 7B run). Retrieval: the same 8000/8002 servers as the 7B run (encoders on GPU 7, started from `../sar-e011-launcher`); the watchdog has been running since 15:53.
- The smoke test was skipped: the 3B smoke from 2026-11-28 already exists (`logs/E011/pilot/partB/qwen3b-instruct/shard_0.run.json`).
