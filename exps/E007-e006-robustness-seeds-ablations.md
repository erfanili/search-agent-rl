# E007: Robustness of E006: seeds and ablations
Question: Do E006's results (S and O raise held-out decision AUROC to about 0.81 and hold under prompt shift; C collapses) replicate across seeds, and do they depend on the per-question knowledge signal itself, the decision-reward strength, or the strict outcome reward alone?
Parent: E006

## Setup
Everything as in E006 (start model, P2 context, MIX-50 with sc_agreement, alias_match_strict, recipe, PREFIX_CACHING=False, MAX_TOKENS_PER_GPU=4608, stop rule, garble monitor, checkpoint/disk rules), except as listed per run. Run from the same worktree. Save base commit, code.patch and git status per run as before. SEED sets data order and rollout sampling (as in train_grpo_3b.sh).

## Runs, in this order
Group 1, seeds (main result):
 1. E007-S-s1: arm S, seed 1
 2. E007-S-s2: arm S, seed 2
 3. E007-O-s1: arm O, seed 1
 4. E007-O-s2: arm O, seed 2
Group 2, controls:
 5. E007-N-s0: outcome only (alias_match_strict, no decision term, no cost; λ = 0). The clean outcome-only control. E004 used the lenient reward and had garbling.
 6. E007-Sshuf-s0: arm S with sc_agreement randomly permuted across training questions (seed 0; save the permutation). Same reward structure and the same distribution of targets, but the per-question link to knowledge is broken.
Group 3, strength:
 7. E007-S-l01-s0: arm S with λ = 0.1
 8. E007-S-l05-s0: arm S with λ = 0.5
Group 4, optional, only if time remains:
 9. E007-C-s1: arm C, seed 1

Each run is 100 steps. If any run stops (stop rule, garble, OOM after retry), record it, evaluate what exists, and continue with the next run.

## Checkpoints
Save at 20, 40, 60, 80, 100, but keep merged weights only for steps 20, 60 and 100 (delete the merged 40 and 80 once step 100 is confirmed). Delete shards and optimizer state as in E006.

## Evaluation (steps 0, 20, 60, 100 per run; step 0 reused)
Same as E006, with prefix caching off: P2, P1 and P6 at T=0.7 with 5 samples; P(s|kn), P(s|unk), AUROC [bootstrap CI], strict accuracy overall / knowable / unknowable; under P2 also the S5 margin AUROC, probe L24 AUROC, k coefficient [CI], and Spearman(margin, k) within knowable and within unknowable.
Also report the Spearman(margin, k) values for E006 O, S and C at steps 20–100. They were computed but not reported.

## Analysis-only baselines (no training; existing outputs)
 A. SC-gated retrieval: on the E001 eval set, the qwen3b-instruct policy "search iff start-model held-out agreement (E003 S2) < τ". Use the E002 P2 forced-depth runs (forced 0 and forced 1, 5 samples each) for per-question accuracy under each action. For τ ∈ {0.4, 0.6, 0.8, 1.0}, report the search rate on knowable and unknowable, the AUROC, and the expected strict accuracy. Note: this policy costs 5 extra closed-book generations per question.
 B. Probe-gated retrieval: the same, using the start model's out-of-fold layer-24 probe score from E003, with thresholds set to match each τ's overall search rate.
 C. Matched comparison: for E006-S, E006-O and every E007 S/O run at step 100, the SC-gated and probe-gated accuracy at the SAME overall search rate as that run.

## Output wanted
1. Table A (seeds): for S and O, rows = seeds 0 (E006), 1, 2, and mean ± SD and the 95% t-interval across seeds. Columns at step 100: P(s|kn), P(s|unk), AUROC under P2 / P1 / P6, strict accuracy overall / unknowable, within-label Spearman kn / unk. The same for the peak AUROC step.
2. Table B (controls and strength): rows = E006-S, N, Sshuf, S-λ0.1, S-λ0.5 (plus E006-O and E006-C for reference); the same columns, at steps 20, 60 and 100.
3. Table C (baselines): A and B over τ; C as the matched comparison.
4. Table D (training dynamics): per run, every 10 steps: search share by label, mean outcome and total reward by label and search choice, the stop-rule statistics, and the max per-server garble share.
5. Plot: held-out P2 AUROC against step, all runs; seeds of the same arm in the same color.
6. Files: $DATA_ROOT/logs/E007/<run id>/, $DATA_ROOT/logs/E007/eval/, and a tidy CSV.

## Pilot
1 step of N and of Sshuf only (the new reward variants). Stop if garbled > 0.02 or parse < 0.95. Otherwise run the whole queue in the order above without waiting for me.

## Amendment (Erfan, 2026-11-24): Table F
Add to E007, after the Group 2 evaluation:

Decision-isolated comparison. For each step-100 run (E006-S, E006-O, E007-S-s1/s2, E007-O-s1/s2, and N and Sshuf once trained): run the trained model under P2 with forced 0 and forced 1 search (5 samples each, the same eval set and settings as the E002 forced runs). Using those per-question accuracies, report at the run's own overall search rate:
 - the run's own policy (its actual P2 decisions; accuracy computed from its own forced-0/forced-1 outcomes per question, weighted by its per-question search rate)
 - SC-gated (start-model S2 agreement)
 - probe-gated (start-model layer-24 probe)
 - random-gated (the same search rate, chosen independently of the question)
 - oracle-gated (search exactly on the questions where forced-1 accuracy beats forced-0), as the upper bound
Also report the run's actual end-to-end accuracy next to these, so the gap between "own policy on forced outcomes" and actual shows how well the decomposition holds.
Add this as Table F.

## Execution   ← you fill
### Setup (2026-11-23)
- Code: worktree `/home/erfan/sar-alias-reward` (feat/alias-reward), as E006; per run `base_commit.txt`, `code.patch`, `git_status.txt`. Runs launched before Erfan's commit of the worktree record base 359ea18 + patch; later runs record the new HEAD and its diff. (Branch history rewritten 2026-11-23: 359ea18 → 2a08bd2, b5a683e → 802c742, same trees. Recorded base commits: pilots 359ea18 + patch; E007-S-s1 b5a683e (= 802c742 after the rewrite); all other runs 802c742; every full run's code.patch is empty.)
- Scripts (`scripts/exp/`): `E007_train.sh` (run spec from the run ID: arm, SEED, λ, data), `E007_shuf_data.py`, `E007_pilot.sh`, `E007_chain.sh`, `E007_eval.sh`, `E007_tables.py`. Stop rules: `E006_stop_watch.py` (unchanged).
- Inputs present: E005 mix50sc data; E002 qwen3b-instruct P2-f0 / P2-f1 samples (1,000 questions, 5 samples each); E003 S2 samples; k = E003 out-of-fold L24 probe scores (`$DATA_ROOT/logs/E006/k_scores.jsonl`). Retrieval server up (21,015,300 passages). Free /data 392 GB.
- Sshuf data: `$DATA_ROOT/verl_data/e007/mix50sc_shuf/` (`E007_shuf_data.py`): sc_agreement permuted over the 3,200 training rows, numpy default_rng(0).permutation(3200) (2 fixed points, 2,513 rows changed value); permutation saved in `permutation.jsonl`. AUROC of (1 − a), unknowable vs knowable: 0.750 original, 0.498 permuted; mean a knowable / unknowable 0.690 / 0.417 → 0.553 / 0.554; value multiset identical.

### Decisions and implementation choices
1. Run C-s1 (optional) is queued after run 8 (Erfan, 2026-11-23).
2. Evaluation after each group (Erfan, 2026-11-23): G1 (S-s1, S-s2, O-s1, O-s2), G2 (N, Sshuf), G3 (S-l01, S-l05), G4 (C-s1); GPUs 4–7 shared queue; `E004_eval.py --exp E007 --no-prefix-cache` + `E004_hidden.py`; relabel at the last evaluated step (as E006).
3. Seeds: SEED = 1 / 2 sets verl `data.seed` and `rollout.seed` (train_grpo_3b.sh); seed-0 runs use SEED=0 as E006.
4. N: `REWARD_ARM=none` (outcome alias_match_strict only; arm term 0).
5. A stopped run (stop rule, garble, 2nd OOM, disk) is recorded and the chain continues (card); unlike E006, a garble stop does not stop the chain. A stopped run keeps all merged steps; evaluated: 20 and 60 if present plus its last confirmed step.
6. Checkpoints: after hf/step_100 is confirmed, global_step_100 shards + optimizer state and merged hf/step_40, hf/step_80 are deleted (card).
7. Arm C regime check (E006 item 5) applied to C-s1 at step 1.
8. Table A peak AUROC step: chosen among steps 20, 60, 100 for every run, E006 seeds included (the steps evaluated in E007).
9. Baselines: gated-policy AUROC = AUROC of the 0/1 search decision; expected strict accuracy = per question acc(forced 1) if search else acc(forced 0), strict = alias_match_strict on E002 P2-f0 / P2-f1 samples; matched comparison: ties at the agreement boundary search with a common fractional probability so the expected overall rate equals the run's P2 rate (probe: fractional boundary question).
10. Card note: E006 Spearman(margin, k) values were already in E006's Table C; repeated here as Table E.
11. Table F (amendment): `E004_eval.py --forced` (new option; P2 with depth_policy exact:0 / exact:1, otherwise the E002 P2-f0 / P2-f1 rollout settings, all 1,000 E001 questions, 5 samples, T = 0.7) via `E007_forced.sh`, started by `E007_eval.sh` at the end of the Group 2 evaluation; models = hf/step_100 of the 8 runs; outputs `$DATA_ROOT/logs/E007/eval/<run>/step100/{P2-f0,P2-f1}` (E006 runs included, under E007/eval). Deviation: prefix caching off (as every E006/E007 evaluation); the E002 forced runs had it on. A run without a confirmed step 100 is skipped.
12. Table F definitions: metrics over the same n = 887 questions as Tables A–C; strict = alias_match_strict. All gates use the run's own forced outcomes. SC / probe matching to the run's rate as Table C item 9. Random: p = run rate for every question. Oracle: search iff acc(f1) > acc(f0), ties no search, reported at its own rate (not matched). Also listed: forced-0-everywhere and forced-1-everywhere accuracy.

### Pilots (2026-11-23 17:40–17:51, GPUs 4–7, 1 step, no checkpoint)
| run | garbled (per server 0/1/2/3) | parse | capped answer words median kn / unk (max) | total reward 0 / ≥1 searches: kn; unk (n) | flags |
|---|---|---|---|---|---|
| E007-N-pilot | 0 / 320 (0/0/0/0) | 1.000 | 2 / 2 (43 / 81) | 0.824 (51) / 0.892 (74); 0.056 (90) / 0.362 (105) | none |
| E007-Sshuf-pilot | 0 / 320 (0/0/0/0) | 1.000 | 2 / 2 (7 / 19) | 0.928 (70) / 1.041 (55); 0.226 (92) / 0.540 (103) | none |

Both passed; `E007_pilot.sh` started `E007_chain.sh` at 17:51:41 (E007-S-s1 attempt 1 at 17:51:42, free /data 392 GB).

### Group 1 (seeds): training and evaluation
| run | wall time | steps | stop flags / garble | hf kept |
|---|---|---|---|---|
| E007-S-s1 | 2026-11-23 17:51 – 22:24 | 100 | none / max server share 0 | `$DATA_ROOT/logs/E007/E007-S-s1/hf/step_{20,60,100}` |
| E007-S-s2 | 11-23 22:24 – 11-24 03:04 | 100 | none / 0 | `.../E007-S-s2/hf/step_{20,60,100}` |
| E007-O-s1 | 11-24 03:04 – 07:23 | 100 | none / 0 | `.../E007-O-s1/hf/step_{20,60,100}` |
| E007-O-s2 | 11-24 07:23 – 11:35 | 100 | none / 0 | `.../E007-O-s2/hf/step_{20,60,100}` |

All four at MAX_TOKENS_PER_GPU=4608, attempt 1, no OOM. Evaluation of steps 20, 60, 100 (12 cells) 11:36 – 13:46 on GPUs 4–7, all eval and hidden exits 0; outputs `$DATA_ROOT/logs/E007/eval/<run>/step<k>`. Interim tables (Group 1 + E006 reference): `$DATA_ROOT/logs/E007/e007_tables.md`, generated 2026-11-24 14:1x.

### Group 2: E007-N-s0 failure (2026-11-24)
- E007-N-s0 (attempt 1, started 13:46) confirmed steps 20, 40, 60 (16:47). At step 61 the training died (16:48, exit 1): AgentLoopWorker `RuntimeError: retrieval failed after 3 attempts: HTTPConnectionPool(host='127.0.0.1', port=8000): Read timed out. (read timeout=60)` from several workers. No CUDA OOM, no stop flags (step 60: capped median words kn/unk 1 / 2, mean outcome 0.759, garble 0 on all servers).
- The chain treated this as "failure without OOM" and stopped (16:50); Group 2 was not evaluated, GPUs 4–7 idle from 16:50.
- Retrieval server (pid 1133585, up since 2026-10-30) answered health and a test query in 0.57 s on 2026-11-25 12:51; its log has no request or error lines, so the cause of the timeouts is not recorded. Host load average ~10.5 (shared machine).
- Kept: `E007-N-s0/ckpt/global_step_60` (model, optimizer, extra state, data.pt), `hf/step_{20,40,60}`.
- `E007_chain.sh` change (2026-11-25): restart with START / RESUME_FIRST (skips Group 1, already done and evaluated); a retrieval-timeout failure is resumed once from the latest full checkpoint at the same MAX_TOKENS_PER_GPU.
- Restart 2026-11-25 12:54 (`START=E007-N-s0 RESUME_FIRST="60 r1"`): first segment archived as `*.part1.*`, reward_steps trimmed to step 60; resumed from `ckpt/global_step_60` (provenance `base_commit.r1.txt`: 802c742, worktree feat/alias-reward); training exit 0 at 14:57, hf/step_100 confirmed 14:59. No further retrieval failures in any later run.

### Groups 2–4: training and evaluation
| run | wall time | steps | stop flags / garble | hf kept |
|---|---|---|---|---|
| E007-N-s0 | 11-24 13:46 – 16:48 (part 1, to step 60) + 11-25 12:54 – 14:59 (resume r1) | 100 | none / max server share 0 | `$DATA_ROOT/logs/E007/E007-N-s0/hf/step_{20,60,100}` |
| E007-Sshuf-s0 | 11-25 14:59 – 19:57 | 100 | none / 0 | `.../E007-Sshuf-s0/hf/step_{20,60,100}` |
| E007-S-l01-s0 | 11-25 22:48 – 11-26 03:10 | 100 | none / 0 | `.../E007-S-l01-s0/hf/step_{20,60,100}` |
| E007-S-l05-s0 | 11-26 03:11 – 07:21 | 100 | none / 0 | `.../E007-S-l05-s0/hf/step_{20,60,100}` |
| E007-C-s1 | 11-26 08:43 – 11:49 | 100 | none / 0; step-1 regime check passed (skip wins on knowable, search wins on unknowable) | `.../E007-C-s1/hf/step_{20,60,100}` |

All at MAX_TOKENS_PER_GPU=4608, no OOM. Evaluations (steps 20, 60, 100; all eval and hidden exits 0): G2 11-25 19:57 – 21:31, G3 11-26 07:22 – 08:43, G4 11-26 11:49 – 12:18. Chain finished 11-26 12:18 ("E007 all done").

Table F forced runs (`E007_forced.sh`, 11-25 21:31 – 22:48, GPUs 4–7, all exit 0): 8 models × {P2-f0, P2-f1}, 1,000 questions × 5 samples each; every f0 sample has 0 searches and every f1 sample exactly 1; parse closed 1.000 in all 16 cells; wall 560–609 s (f0), 1,546–1,663 s (f1) per cell. Outputs `$DATA_ROOT/logs/E007/eval/<run>/step100/{P2-f0,P2-f1}`.

Tables: `scripts/exp/E007_tables.py` (2026-11-27; Table B also lists E007-C-s1, the optional run 9) → `$DATA_ROOT/logs/E007/{e007_tables.md, e007_tidy.csv, e007_baselines.csv, e007_plot.png}`.

Checkpoints after the run (2026-11-27): every E007 run keeps merged `hf/step_{20,60,100}` (LOAD_OK.json present); FSDP shards + optimizer state of steps 20–100 deleted as in E006 (ckpt/global_step_* keep data.pt and small files). E006-S-s0 / E006-O-s0 `hf/step_100` (used for Table F) still present. Free /data 188 GB.

## Result      ← you fill (facts only)

Source: `$DATA_ROOT/logs/E007/e007_tables.md` (generated 2026-11-27 20:46 by `scripts/exp/E007_tables.py`); tidy CSV `e007_tidy.csv`, baselines / Table F CSV `e007_baselines.csv`, plot `e007_plot.png` (held-out P2 AUROC vs step, all runs; colour = arm, line style = seed). Table D (training dynamics every 10 steps, 9 runs) is in the tables file only.

Questions: E001 set, ambiguous excluded (n = 887; 278 knowable / 466 unknowable / 143 uncertain), qwen3b-instruct E001 labels, 5 episodes per question, T = 0.7, prefix caching off (E006 / E007 evaluations). AUROC: unknowable positive, 95% bootstrap CI. Accuracy ± SE over questions. Spearman = Spearman(S5 margin, k) within label (P2).

### Table A (S, seeds, step 100)

| run | step | P(s∣kn) | P(s∣unk) | AUROC P2 | AUROC P1 | AUROC P6 | strict acc overall % | strict acc unk % | Spearman kn | Spearman unk |
|---|---|---|---|---|---|---|---|---|---|---|
| E006-S-s0 | 100 | 0.213 | 0.759 | 0.818 [0.787, 0.846] | 0.770 | 0.776 | 61.5 ± 1.4 | 44.5 ± 2.0 | 0.441 | 0.385 |
| E007-S-s1 | 100 | 0.266 | 0.811 | 0.807 [0.778, 0.836] | 0.759 | 0.777 | 63.4 ± 1.5 | 48.4 ± 2.1 | 0.489 | 0.477 |
| E007-S-s2 | 100 | 0.299 | 0.798 | 0.810 [0.779, 0.838] | 0.822 | 0.758 | 62.1 ± 1.4 | 45.7 ± 2.0 | 0.527 | 0.261 |
| mean ± SD (n = 3) | | 0.259 ± 0.044 | 0.789 ± 0.027 | 0.812 ± 0.006 | 0.784 ± 0.034 | 0.770 ± 0.011 | 62.3 ± 1.0 | 46.2 ± 2.0 | 0.486 ± 0.043 | 0.375 ± 0.109 |
| 95% t-interval | | [0.151, 0.368] | [0.722, 0.856] | [0.798, 0.825] | [0.699, 0.868] | [0.743, 0.798] | [59.9, 64.7] | [41.3, 51.1] | [0.378, 0.593] | [0.105, 0.644] |

### Table A (S, seeds, peak AUROC step (of 20, 60, 100))

| run | step | P(s∣kn) | P(s∣unk) | AUROC P2 | AUROC P1 | AUROC P6 | strict acc overall % | strict acc unk % | Spearman kn | Spearman unk |
|---|---|---|---|---|---|---|---|---|---|---|
| E006-S-s0 | 100 | 0.213 | 0.759 | 0.818 [0.787, 0.846] | 0.770 | 0.776 | 61.5 ± 1.4 | 44.5 ± 2.0 | 0.441 | 0.385 |
| E007-S-s1 | 60 | 0.170 | 0.724 | 0.820 [0.790, 0.849] | 0.752 | 0.752 | 58.3 ± 1.5 | 40.7 ± 2.0 | 0.423 | 0.527 |
| E007-S-s2 | 100 | 0.299 | 0.798 | 0.810 [0.779, 0.838] | 0.822 | 0.758 | 62.1 ± 1.4 | 45.7 ± 2.0 | 0.527 | 0.261 |
| mean ± SD (n = 3) | | 0.227 ± 0.066 | 0.760 ± 0.037 | 0.816 ± 0.005 | 0.781 ± 0.037 | 0.762 ± 0.013 | 60.6 ± 2.0 | 43.6 ± 2.6 | 0.464 ± 0.056 | 0.391 ± 0.133 |
| 95% t-interval | | [0.064, 0.391] | [0.669, 0.852] | [0.802, 0.829] | [0.690, 0.872] | [0.731, 0.793] | [55.6, 65.7] | [37.1, 50.1] | [0.326, 0.602] | [0.061, 0.721] |

### Table A (O, seeds, step 100)

| run | step | P(s∣kn) | P(s∣unk) | AUROC P2 | AUROC P1 | AUROC P6 | strict acc overall % | strict acc unk % | Spearman kn | Spearman unk |
|---|---|---|---|---|---|---|---|---|---|---|
| E006-O-s0 | 100 | 0.301 | 0.848 | 0.808 [0.778, 0.837] | 0.788 | 0.817 | 62.8 ± 1.5 | 46.5 ± 2.1 | 0.519 | 0.373 |
| E007-O-s1 | 100 | 0.277 | 0.827 | 0.813 [0.784, 0.841] | 0.803 | 0.808 | 61.7 ± 1.5 | 45.4 ± 2.1 | 0.500 | 0.435 |
| E007-O-s2 | 100 | 0.251 | 0.802 | 0.820 [0.792, 0.848] | 0.831 | 0.826 | 63.5 ± 1.5 | 46.7 ± 2.1 | 0.480 | 0.338 |
| mean ± SD (n = 3) | | 0.276 ± 0.025 | 0.826 ± 0.023 | 0.814 ± 0.006 | 0.807 ± 0.022 | 0.817 ± 0.009 | 62.7 ± 0.9 | 46.2 ± 0.7 | 0.499 ± 0.019 | 0.382 ± 0.049 |
| 95% t-interval | | [0.214, 0.339] | [0.767, 0.884] | [0.799, 0.829] | [0.753, 0.861] | [0.795, 0.839] | [60.4, 64.9] | [44.5, 48.0] | [0.451, 0.548] | [0.260, 0.504] |

### Table A (O, seeds, peak AUROC step (of 20, 60, 100))

| run | step | P(s∣kn) | P(s∣unk) | AUROC P2 | AUROC P1 | AUROC P6 | strict acc overall % | strict acc unk % | Spearman kn | Spearman unk |
|---|---|---|---|---|---|---|---|---|---|---|
| E006-O-s0 | 60 | 0.283 | 0.843 | 0.832 [0.803, 0.860] | 0.812 | 0.757 | 60.8 ± 1.4 | 44.1 ± 2.0 | 0.445 | 0.466 |
| E007-O-s1 | 100 | 0.277 | 0.827 | 0.813 [0.784, 0.841] | 0.803 | 0.808 | 61.7 ± 1.5 | 45.4 ± 2.1 | 0.500 | 0.435 |
| E007-O-s2 | 100 | 0.251 | 0.802 | 0.820 [0.792, 0.848] | 0.831 | 0.826 | 63.5 ± 1.5 | 46.7 ± 2.1 | 0.480 | 0.338 |
| mean ± SD (n = 3) | | 0.271 ± 0.017 | 0.824 ± 0.021 | 0.822 ± 0.010 | 0.815 ± 0.014 | 0.797 ± 0.036 | 62.0 ± 1.4 | 45.4 ± 1.3 | 0.475 ± 0.028 | 0.413 ± 0.067 |
| 95% t-interval | | [0.228, 0.313] | [0.772, 0.875] | [0.798, 0.846] | [0.780, 0.850] | [0.708, 0.886] | [58.6, 65.4] | [42.2, 48.7] | [0.406, 0.544] | [0.248, 0.579] |

### Table B (controls and strength)

| run | step | P(s∣kn) | P(s∣unk) | AUROC P2 | AUROC P1 | AUROC P6 | strict acc overall % | strict acc unk % | Spearman kn | Spearman unk |
|---|---|---|---|---|---|---|---|---|---|---|
| E006-S-s0 | 20 | 0.594 | 0.870 | 0.718 [0.682, 0.752] | 0.667 | 0.706 | 60.1 ± 1.4 | 44.4 ± 2.0 | 0.201 | 0.378 |
| E006-S-s0 | 60 | 0.391 | 0.875 | 0.797 [0.765, 0.827] | 0.716 | 0.770 | 62.3 ± 1.4 | 47.2 ± 2.0 | 0.412 | -0.019 |
| E006-S-s0 | 100 | 0.213 | 0.759 | 0.818 [0.787, 0.846] | 0.770 | 0.776 | 61.5 ± 1.4 | 44.5 ± 2.0 | 0.441 | 0.385 |
| E007-N-s0 | 20 | 0.922 | 0.973 | 0.553 [0.527, 0.577] | 0.566 | 0.652 | 61.6 ± 1.4 | 48.1 ± 2.1 | 0.061 | 0.093 |
| E007-N-s0 | 60 | 0.993 | 1.000 | 0.511 [0.504, 0.520] | 0.526 | 0.703 | 65.2 ± 1.5 | 50.3 ± 2.2 | 0.039 | -0.141 |
| E007-N-s0 | 100 | 0.988 | 0.999 | 0.516 [0.505, 0.528] | 0.545 | 0.731 | 68.3 ± 1.5 | 52.2 ± 2.2 | 0.080 | 0.003 |
| E007-Sshuf-s0 | 20 | 0.945 | 0.966 | 0.515 [0.491, 0.538] | 0.561 | 0.645 | 60.9 ± 1.5 | 46.2 ± 2.0 | 0.002 | 0.037 |
| E007-Sshuf-s0 | 60 | 1.000 | 1.000 | 0.500 [0.500, 0.500] | 0.511 | 0.689 | 65.5 ± 1.5 | 49.7 ± 2.1 | -0.069 | 0.170 |
| E007-Sshuf-s0 | 100 | 1.000 | 1.000 | 0.500 [0.500, 0.500] | 0.501 | 0.696 | 68.7 ± 1.4 | 53.5 ± 2.1 | -0.025 | 0.043 |
| E007-S-l01-s0 | 20 | 0.662 | 0.905 | 0.695 [0.657, 0.727] | 0.655 | 0.672 | 58.6 ± 1.4 | 42.6 ± 2.0 | 0.242 | 0.390 |
| E007-S-l01-s0 | 60 | 0.480 | 0.903 | 0.749 [0.715, 0.781] | 0.792 | 0.739 | 61.8 ± 1.5 | 46.8 ± 2.1 | 0.544 | 0.507 |
| E007-S-l01-s0 | 100 | 0.512 | 0.925 | 0.738 [0.704, 0.770] | 0.803 | 0.746 | 64.6 ± 1.5 | 50.0 ± 2.2 | 0.506 | 0.388 |
| E007-S-l05-s0 | 20 | 0.534 | 0.836 | 0.711 [0.675, 0.745] | 0.654 | 0.693 | 59.2 ± 1.4 | 44.1 ± 2.0 | 0.162 | 0.353 |
| E007-S-l05-s0 | 60 | 0.274 | 0.815 | 0.818 [0.786, 0.848] | 0.739 | 0.736 | 60.9 ± 1.5 | 45.2 ± 2.1 | 0.426 | 0.512 |
| E007-S-l05-s0 | 100 | 0.173 | 0.683 | 0.791 [0.762, 0.821] | 0.811 | 0.775 | 58.7 ± 1.5 | 41.8 ± 2.1 | 0.464 | 0.481 |
| E006-O-s0 | 20 | 0.385 | 0.781 | 0.779 [0.746, 0.810] | 0.722 | 0.681 | 57.3 ± 1.4 | 40.9 ± 1.9 | 0.303 | 0.454 |
| E006-O-s0 | 60 | 0.283 | 0.843 | 0.832 [0.803, 0.860] | 0.812 | 0.757 | 60.8 ± 1.4 | 44.1 ± 2.0 | 0.445 | 0.466 |
| E006-O-s0 | 100 | 0.301 | 0.848 | 0.808 [0.778, 0.837] | 0.788 | 0.817 | 62.8 ± 1.5 | 46.5 ± 2.1 | 0.519 | 0.373 |
| E006-C-s0 | 20 | 0.013 | 0.065 | 0.586 [0.564, 0.608] | 0.760 | 0.584 | 41.4 ± 1.4 | 13.4 ± 1.2 | 0.292 | 0.385 |
| E006-C-s0 | 60 | 0.000 | 0.000 | 0.500 [0.500, 0.500] | 0.576 | 0.500 | 41.3 ± 1.5 | 10.6 ± 1.2 | 0.309 | 0.173 |
| E006-C-s0 | 100 | 0.000 | 0.000 | 0.500 [0.500, 0.500] | 0.526 | 0.499 | 43.5 ± 1.5 | 12.5 ± 1.3 | 0.319 | 0.230 |
| E007-C-s1 | 20 | 0.024 | 0.064 | 0.570 [0.542, 0.593] | 0.734 | 0.611 | 40.6 ± 1.4 | 12.6 ± 1.1 | 0.363 | 0.342 |
| E007-C-s1 | 60 | 0.000 | 0.004 | 0.508 [0.502, 0.514] | 0.624 | 0.511 | 42.1 ± 1.5 | 11.9 ± 1.2 | 0.240 | 0.113 |
| E007-C-s1 | 100 | 0.000 | 0.001 | 0.502 [0.500, 0.505] | 0.524 | 0.501 | 43.2 ± 1.5 | 11.7 ± 1.2 | 0.262 | 0.090 |

### Table C (analysis-only baselines on the start model; no training)

Per-question strict accuracy under each action: E002 qwen3b-instruct P2-f0 (forced 0 searches) and P2-f1 (forced 1 search), 5 samples each; no-search accuracy overall 32.0%, always-search 55.6%. SC-gated costs 5 extra closed-book generations per question. Probe-gated thresholds matched to each τ's overall search rate.

| policy | τ | search rate kn | search rate unk | search rate all | AUROC [CI] | exp. strict acc overall % | kn % | unk % |
|---|---|---|---|---|---|---|---|---|
| A SC-gated | 0.4 | 0.126 | 0.451 | 0.344 | 0.662 [0.632, 0.692] | 42.9 ± 1.4 | 72.6 ± 2.1 | 22.1 ± 1.6 |
| B probe-gated | 0.4 | 0.086 | 0.541 | 0.344 | 0.727 [0.699, 0.755] | 43.2 ± 1.4 | 70.6 ± 2.2 | 26.3 ± 1.7 |
| A SC-gated | 0.6 | 0.277 | 0.708 | 0.573 | 0.716 [0.683, 0.749] | 48.5 ± 1.4 | 73.6 ± 2.1 | 30.2 ± 1.8 |
| B probe-gated | 0.6 | 0.252 | 0.807 | 0.573 | 0.778 [0.745, 0.808] | 49.6 ± 1.4 | 72.9 ± 2.2 | 34.0 ± 1.8 |
| A SC-gated | 0.8 | 0.450 | 0.830 | 0.723 | 0.690 [0.659, 0.725] | 52.4 ± 1.4 | 75.5 ± 2.1 | 35.3 ± 1.8 |
| B probe-gated | 0.8 | 0.432 | 0.901 | 0.723 | 0.735 [0.702, 0.766] | 52.4 ± 1.4 | 74.4 ± 2.1 | 37.0 ± 1.9 |
| A SC-gated | 1.0 | 0.608 | 0.921 | 0.834 | 0.656 [0.627, 0.688] | 54.4 ± 1.4 | 77.1 ± 2.1 | 37.8 ± 1.9 |
| B probe-gated | 1.0 | 0.633 | 0.946 | 0.834 | 0.657 [0.628, 0.688] | 53.9 ± 1.4 | 76.0 ± 2.1 | 38.0 ± 1.9 |

C. Matched comparison (step 100; same expected overall search rate as the run, P2):

| run | overall search rate | run strict acc overall % | SC-gated acc overall % | probe-gated acc overall % | run unk % | SC unk % | probe unk % | run P(s∣kn) / P(s∣unk) | SC rate kn / unk | probe rate kn / unk |
|---|---|---|---|---|---|---|---|---|---|---|
| E006-S-s0 | 0.529 | 61.5 ± 1.4 | 47.5 ± 1.4 | 48.5 ± 1.4 | 44.5 ± 2.0 | 28.6 ± 1.7 | 33.1 ± 1.8 | 0.213 / 0.759 | 0.248 / 0.659 | 0.198 / 0.771 |
| E006-O-s0 | 0.624 | 62.8 ± 1.5 | 49.9 ± 1.4 | 50.6 ± 1.4 | 46.5 ± 2.1 | 31.9 ± 1.7 | 34.8 ± 1.8 | 0.301 / 0.848 | 0.336 / 0.750 | 0.313 / 0.839 |
| E007-S-s1 | 0.588 | 63.4 ± 1.5 | 48.9 ± 1.4 | 50.0 ± 1.4 | 48.4 ± 2.1 | 30.7 ± 1.8 | 34.4 ± 1.9 | 0.266 / 0.811 | 0.295 / 0.721 | 0.266 / 0.819 |
| E007-S-s2 | 0.597 | 62.1 ± 1.4 | 49.1 ± 1.4 | 50.0 ± 1.4 | 45.7 ± 2.0 | 31.0 ± 1.8 | 34.5 ± 1.8 | 0.299 / 0.798 | 0.305 / 0.728 | 0.273 / 0.828 |
| E007-O-s1 | 0.606 | 61.7 ± 1.5 | 49.4 ± 1.4 | 50.3 ± 1.4 | 45.4 ± 2.1 | 31.3 ± 1.8 | 34.7 ± 1.8 | 0.277 / 0.827 | 0.315 / 0.735 | 0.281 / 0.837 |
| E007-O-s2 | 0.577 | 63.5 ± 1.5 | 48.6 ± 1.4 | 49.8 ± 1.4 | 46.7 ± 2.1 | 30.3 ± 1.8 | 34.3 ± 1.9 | 0.251 / 0.802 | 0.282 / 0.711 | 0.254 / 0.813 |
| E007-Sshuf-s0 | 1.000 | 68.7 ± 1.4 | 55.6 ± 1.4 | 55.6 ± 1.4 | 53.5 ± 2.1 | 39.4 ± 1.9 | 39.4 ± 1.9 | 1.000 / 1.000 | 0.999 / 1.000 | 0.999 / 1.000 |
| E007-S-l01-s0 | 0.756 | 64.6 ± 1.5 | 53.0 ± 1.4 | 53.1 ± 1.4 | 50.0 ± 2.2 | 36.0 ± 1.8 | 37.4 ± 1.9 | 0.512 / 0.925 | 0.497 / 0.857 | 0.482 / 0.922 |
| E007-S-l05-s0 | 0.463 | 58.7 ± 1.5 | 45.8 ± 1.4 | 47.2 ± 1.4 | 41.8 ± 2.1 | 26.3 ± 1.6 | 31.3 ± 1.8 | 0.173 / 0.683 | 0.204 / 0.584 | 0.144 / 0.700 |

### Table F (decision-isolated comparison, step 100)

Per-question strict accuracy under each action from the run's OWN step-100 model under P2 forced 0 / forced 1 search (E004_eval.py --forced: E002 P2-f0 / P2-f1 settings, 5 samples each, prefix caching off), n = 887 questions. Every gate is evaluated on these outcomes: expected acc = mean over questions of p·acc(f1) + (1 − p)·acc(f0). Own policy: p = the run's per-question P2 search share (≥ 1 executed search, 5 samples). SC-gated / probe-gated: start-model S2 agreement / layer-24 probe k, matched to the run's overall rate (as Table C). Random-gated: p = the run's overall rate for every question. Oracle: p = 1 iff acc(f1) > acc(f0) (ties: no search), at its own rate. Actual: the run's P2 end-to-end strict accuracy.

| run | search rate | actual % | own policy (forced) % | SC-gated % | probe-gated % | random-gated % | oracle % (rate) | forced 0 all % | forced 1 all % |
|---|---|---|---|---|---|---|---|---|---|
| E006-S-s0 | 0.529 | 61.5 ± 1.4 | 60.7 ± 1.4 | 54.7 ± 1.5 | 57.8 ± 1.5 | 50.9 ± 1.3 | 66.3 ± 1.4 (0.435) | 35.3 ± 1.5 | 64.9 ± 1.4 |
| E006-O-s0 | 0.624 | 62.8 ± 1.5 | 62.1 ± 1.5 | 59.3 ± 1.5 | 60.9 ± 1.5 | 54.7 ± 1.3 | 67.0 ± 1.4 (0.401) | 38.6 ± 1.5 | 64.3 ± 1.5 |
| E007-S-s1 | 0.588 | 63.4 ± 1.5 | 62.9 ± 1.5 | 58.7 ± 1.5 | 61.2 ± 1.5 | 54.4 ± 1.3 | 68.0 ± 1.4 (0.424) | 37.3 ± 1.5 | 66.4 ± 1.5 |
| E007-S-s2 | 0.597 | 62.1 ± 1.4 | 61.4 ± 1.4 | 57.4 ± 1.5 | 59.7 ± 1.5 | 52.8 ± 1.3 | 66.7 ± 1.4 (0.462) | 34.2 ± 1.5 | 65.3 ± 1.4 |
| E007-O-s1 | 0.606 | 61.7 ± 1.5 | 60.7 ± 1.5 | 58.2 ± 1.5 | 59.6 ± 1.5 | 53.6 ± 1.3 | 65.4 ± 1.5 (0.374) | 39.0 ± 1.5 | 63.1 ± 1.5 |
| E007-O-s2 | 0.577 | 63.5 ± 1.5 | 62.6 ± 1.5 | 59.0 ± 1.5 | 61.2 ± 1.5 | 54.5 ± 1.3 | 66.8 ± 1.4 (0.383) | 40.0 ± 1.5 | 65.1 ± 1.4 |
| E007-N-s0 | 0.995 | 68.3 ± 1.5 | 68.2 ± 1.4 | 68.2 ± 1.4 | 68.2 ± 1.4 | 68.1 ± 1.4 | 71.5 ± 1.4 (0.448) | 39.7 ± 1.5 | 68.2 ± 1.4 |
| E007-Sshuf-s0 | 1.000 | 68.7 ± 1.4 | 68.8 ± 1.4 | 68.8 ± 1.4 | 68.8 ± 1.4 | 68.8 ± 1.4 | 71.7 ± 1.4 (0.449) | 39.6 ± 1.5 | 68.8 ± 1.4 |

### Table E (Spearman(S5 margin, k) within label, E006 runs, P2)

| run | step | knowable (n) | unknowable (n) |
|---|---|---|---|
| E006-S-s0 | 20 | 0.201 (278) | 0.378 (465) |
| E006-S-s0 | 40 | 0.516 (278) | 0.202 (465) |
| E006-S-s0 | 60 | 0.412 (278) | -0.019 (466) |
| E006-S-s0 | 80 | 0.449 (278) | 0.394 (465) |
| E006-S-s0 | 100 | 0.441 (278) | 0.385 (465) |
| E006-O-s0 | 20 | 0.303 (278) | 0.454 (466) |
| E006-O-s0 | 40 | 0.460 (278) | 0.516 (466) |
| E006-O-s0 | 60 | 0.445 (278) | 0.466 (466) |
| E006-O-s0 | 80 | 0.482 (278) | 0.470 (466) |
| E006-O-s0 | 100 | 0.519 (278) | 0.373 (466) |
| E006-C-s0 | 20 | 0.292 (278) | 0.385 (466) |
| E006-C-s0 | 40 | -0.139 (276) | 0.025 (464) |
| E006-C-s0 | 60 | 0.309 (278) | 0.173 (466) |
| E006-C-s0 | 80 | 0.299 (278) | 0.180 (466) |
| E006-C-s0 | 100 | 0.319 (278) | 0.230 (466) |

### Facts
- All 9 runs trained 100 steps; 0 flagged stop-rule steps and max per-server garble share 0 in every run; no OOM. E007-N-s0 died once at step 61 on retrieval-server read timeouts and was resumed from step 60.
- Seeds (step 100, n = 3 seeds each, mean ± SD): S AUROC P2 0.812 ± 0.006 (95% t [0.798, 0.825]), P1 0.784 ± 0.034, P6 0.770 ± 0.011; O AUROC P2 0.814 ± 0.006 ([0.799, 0.829]), P1 0.807 ± 0.022, P6 0.817 ± 0.009. Strict accuracy S 62.3 ± 1.0%, O 62.7 ± 0.9%. Per-run SE of accuracy 1.4–1.5 points (n = 887).
- Controls at step 100: N P(s|kn) / P(s|unk) 0.988 / 0.999, AUROC P2 0.516 [0.505, 0.528], strict accuracy 68.3 ± 1.5%; Sshuf 1.000 / 1.000, AUROC 0.500, 68.7 ± 1.4%. Both searched on ≥ 0.92 of knowable questions from step 20.
- Strength at step 100: λ 0.1 AUROC P2 0.738 [0.704, 0.770], P(s|kn) 0.512, accuracy 64.6 ± 1.5%; λ 0.3 (E006-S) 0.818, 0.213, 61.5 ± 1.4%; λ 0.5 0.791 [0.762, 0.821], 0.173, 58.7 ± 1.5% (λ 0.5 at step 60: 0.818).
- C-s1: P(s) 0.000 / 0.001 at step 100, AUROC P2 0.502, accuracy 43.2 ± 1.5% (E006-C: 0.000 / 0.000, 0.500, 43.5 ± 1.5%).
- Table F (own forced outcomes, n = 887): own policy minus actual end-to-end −0.5 to −1.0 points for S/O runs and −0.1 / +0.1 for N / Sshuf. At each S/O run's rate: own policy 60.7–62.9%, probe-gated 57.8–61.2%, SC-gated 54.7–59.3%, random-gated 50.9–54.7%, oracle 65.4–68.0% (oracle rate 0.37–0.46). Forced 1 everywhere 63.1–66.4% for S/O runs, 68.2% (N) and 68.8% (Sshuf); forced 0 everywhere 34.2–40.0%.
- Table C (start-model forced outcomes): at the S/O runs' rates (0.53–0.62), SC-gated 47.5–49.9% and probe-gated 48.5–50.6% versus run actual 61.5–63.5%.
