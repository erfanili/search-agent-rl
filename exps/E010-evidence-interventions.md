# E010: Does the stop decision follow the evidence or the question? (evidence interventions)
Question: Holding the question fixed and changing only the retrieved evidence, does each model's next search/stop decision change in the direction the evidence requires, and are the single-hop-trained models (S, O) more evidence-sensitive than outcome-only (N) and untrained models?
Parent: E009

## Setup
- Models: qwen3b-instruct, E006-S-s0, E006-O-s0, E007-N-s0 (all hf/step_100), qwen7b-instruct. Prompt P2. Closed corpus (port 8001), top-3, prefix caching off.
- Data: E009 Part A's 300-question MuSiQue sample (100 per hop count).
- Paired forks: generate each episode up to a fork point, then continue the SAME prefix under different <information> contents, 5 continuations each at T=0.7. Everything after the fork is free (normal rollout, at most 6 searches total).
- Fork 1, at the first search (d=1), three branches:
  - REAL: the actual retrieval
  - INJECT-ALL: gold support paragraphs for ALL hops (up to 3 passages; if more than 3 hops, concatenate the rest into the third)
  - INJECT-PART: gold support paragraphs for all hops except the last
- Fork 2, at the first search whose retrieval covers a new hop (alias rule), two branches:
  - REAL: the actual retrieval
  - DROP: replace the passages with the top-3 for the same query, excluding any passage containing a gold alias of any hop of this question
  (Skip questions with no such search and report the count.)
- Per branch, record: the action at the next decision point (search vs answer), the number of further searches, final correctness (strict and F1), and coverage.

## Output wanted
1. Table A (Fork 1), per model: P(answer immediately) and mean further searches for REAL / INJECT-ALL / INJECT-PART, plus accuracy. Evidence sensitivity: P(answer | INJECT-ALL) − P(answer | INJECT-PART), with a question-level bootstrap CI.
2. Table B (Fork 2), per model: P(search again at the next decision) for REAL vs DROP, mean further searches, accuracy. Sensitivity: P(search | DROP) − P(search | REAL), with CI.
3. Table C: both sensitivities by hop count.
4. 3 example forks per model (full text), including at least one where the decision changed.
5. Files: $DATA_ROOT/logs/E010/... and a tidy CSV.

## Pilot
20 questions × qwen3b-instruct and E006-S-s0, all branches. Check that INJECT branches contain exactly the gold paragraphs, that DROP passages contain no gold alias, and that parse is ≥ 0.95. Stop if any check fails; otherwise run everything without waiting for me, then start E011.

## Execution   ← you fill
### Setup (2026-11-28)
- Repo main 320f7a0 with unstaged changes; no shared code changed.
- Checkpoints present, each with LOAD_OK.json: `$DATA_ROOT/logs/E006/E006-S-s0/hf/step_100`, `$DATA_ROOT/logs/E006/E006-O-s0/hf/step_100` and `$DATA_ROOT/logs/E007/E007-N-s0/hf/step_100`. qwen3b-instruct and qwen7b-instruct come from the HF cache. The closed-corpus server is on port 8001.
- Questions: `$DATA_ROOT/logs/E009/ids_partA.txt` (300). Pilot: `$DATA_ROOT/logs/E009/pilot_ids.txt` (20).
- Scripts: `scripts/exp/E010_forks.py`, `E010_tables.py`, `E010_pilot.sh`, `E010_run.sh`, and `E010_retrieval_watchdog.sh` (a copy of E009's that logs to `logs/E010/`; running since 15:49:36).
- E011: no card has been received.

### Decisions (Erfan, 2026-11-28, answers to questions before the run)
1. Fork 1 base: draw free P2 episodes with seeds (id, "base", t), t = 0..9. Use the first one that emits `<search>`. If none of the 10 does, skip the question and count it.
2. Fork 2 base: a separate draw of the same kind. Use the first episode with a search that covers a new hop. If there is none, skip the question and count it. In practice one sequence of draws serves both forks: it stops once both forks are found.
3. One base prefix per question; 5 continuations per branch. All branches of a fork share the continuation seeds (id, fork, "cont", j).

### Implementation choices
- Fork point: right after the model's fork-search segment (`... </search>`), before `<information>`. REAL reuses the base episode's own block ids.
- Continuation budget: r = 6 − (searches up to and including the fork search). The continuation runs with max:r and max_turns r (one final turn without retrieval, as in a normal rollout). Response budget = 4,096 − prefix tokens − block tokens.
- INJECT blocks:
  - The gold support paragraphs (`support_doc_id` in the closed corpus) in hop order, in Search-R1 format, not cut to 500 tokens.
  - For more than 3 hops, the body of the third passage is hop 3's text followed, for each later hop, by a line "(Title: <title>) <text>".
  - For 2 hops, INJECT-PART is 1 passage.
- DROP: the first 3 passages of the same query's top 100 whose title + text contain no gold alias of any hop (E008 alias rule), cut to 500 tokens.
- Next decision: the first `<search>` or `<answer>` tag written after the block. If the environment wrote it, it is marked forced. If there is no tag, the continuation counts as neither search nor answer.
- Scores:
  - strict: alias_match_strict
  - E001: cover_match
  - token-F1: on the parsed answer; 0 if no answer was parsed
- Coverage: alias rule over all passages in the episode, including the branch block.

### Pilot (2026-11-28 15:49–15:54; GPUs 4–5; `$DATA_ROOT/logs/E010/pilot/`: e010_tables.md, e010_examples.md, e010_continuations.csv)
- Wall time: qwen3b-instruct 188 s, E006-S-s0 244 s.
- Questions with a fork:
  - qwen3b-instruct: fork 1 for 16 of 20, fork 2 for 16 of 20, from 101 base episodes
  - E006-S-s0: fork 1 for 20 of 20, fork 2 for 20 of 20, from 26 base episodes
- Checks:
  - INJECT blocks were exactly the gold paragraphs: 32 / 32 (qwen3b-instruct) and 40 / 40 (E006-S-s0).
  - DROP blocks had 3 passages and no gold alias: 16 / 16 and 20 / 20.
  - Every continuation had a next action.
- Parse (closed `<answer>`) by branch:
  - qwen3b-instruct: fork 1 REAL 0.938, INJECT-ALL 0.988, INJECT-PART 0.938; fork 2 REAL 0.963, DROP 0.912
  - E006-S-s0: 0.990–1.000 in every branch
- **Stop check failed:** qwen3b-instruct's parse rate was below 0.95 in three branches (minimum 0.912, fork 2 DROP). All 21 non-closed continuations, out of 400, are "untagged" with finish turn_budget, after 2–3 further searches. In each, the model wrote text without an action tag and received the invalid-action message (a retry). That used up turns, and the final turn was a `<search>`, which ends the episode with no answer. E006-S-s0 has 3 such cases out of 500.
- For reference, E008 P2 free parse on the same 300 questions: qwen3b-instruct 0.979 overall and 0.936 in episodes with at least one search (n 487); E006-S-s0 0.990 and 0.989.
- Per the card, the full run was not launched.

### Waiver of the parse stop check (Erfan, 2026-11-28)
- Erfan waived the parse ≥ 0.95 check for qwen3b-instruct. Reason given: qwen3b-instruct parsed at 0.936 in E008's free P2 rollouts with at least one search, on the same 300 questions (n 487), so this is baseline behavior.
- The full run goes ahead as is:
  - Unanswered continuations are kept.
  - They count as wrong for accuracy (strict, E001 and token-F1 all score 0).
  - Tables A and B report the parse rate per branch.
  - The sensitivities use the next-decision action, which is recorded for every continuation.
  - As a robustness check, each sensitivity is also reported on parsed continuations only: per question, rates over the continuations with a closed `<answer>` in each branch; questions with none in a branch are dropped. Added to `E010_tables.py`.
- The tables still print the STOP line for parse; for this run it is covered by the waiver.

### Full run
- Queue started 2026-11-28 15:57:53 (`E010_run.sh`, GPUs 4–7). Order: qwen7b-instruct, E006-S-s0, E006-O-s0, E007-N-s0, qwen3b-instruct.
- All 5 jobs exited 0 on the first attempt. The queue finished at 17:01:34 and the tables at 17:01:39. The retrieval watchdog logged no restarts.
- Wall time and GPU per model:

| model | wall time | GPU |
|---|---|---|
| qwen7b-instruct | 2,579 s | 7 |
| E006-S-s0 | 2,915 s | 5 |
| E006-O-s0 | 3,400 s | 6 |
| E007-N-s0 | 1,848 s | 4 |
| qwen3b-instruct | 1,956 s | 4, after E007-N-s0 |

- Outputs (`$DATA_ROOT/logs/E010/`):
  - `e010_tables.md`, `e010_examples.md` (3 example forks per model, full text) and `e010_continuations.csv` (tidy, one row per continuation).
  - Per model: `<model>/{forks.jsonl, base.jsonl, run.json, run.log}`.
- After the run, the checkpoints E006-S-s0, E006-O-s0 and E007-N-s0 (hf/step_100) are still present, each with LOAD_OK.json.
- Base episodes (up to 10 per question) and the questions skipped for lack of a fork:

| model | base episodes | fork 1 skipped | fork 2 skipped |
|---|---|---|---|
| qwen3b-instruct | 1,311 | 39 / 300 | 52 / 300 |
| E006-S-s0 | 494 | 7 / 300 | 13 / 300 |
| E006-O-s0 | 421 | 4 / 300 | 8 / 300 |
| E007-N-s0 | 414 | 0 / 300 | 6 / 300 |
| qwen7b-instruct | 1,757 | 110 / 300 | 116 / 300 |

- Checks on the full run:
  - INJECT blocks were exactly the gold paragraphs in every case.
  - DROP failed for 1 question per model, the same question each time: musique_dev_1206. Its last-hop aliases include "in" / "IN", so all top-100 passages contain a gold alias and were excluded. The DROP block there holds 0 passages. The question is kept in Table B.
  - Parse: qwen3b-instruct fork 2 DROP is 0.945; this is covered by the waiver. Every other branch of every model is ≥ 0.953.
  - The tables print STOP lines for these; they are covered by the waiver and the note above.

## Result      ← you fill (facts only)
Full tables are in `$DATA_ROOT/logs/E010/e010_tables.md`; example forks are in `e010_examples.md`. Rates are per-question means over 5 continuations; table cells are mean ± SE over questions. Sensitivity CIs come from 1,000 bootstrap resamples of questions.

### Table A (fork 1, at the first search; per question means over 5 continuations)

| model | n q (skipped) | branch | P(answer immediately) | mean further searches | strict acc | token-F1 | E001 acc | hops covered (share) | parse rate |
|---|---|---|---|---|---|---|---|---|---|
| qwen3b-instruct | 261 (39) | REAL | 0.769 ± 0.019 | 0.411 ± 0.035 | 0.110 ± 0.016 | 0.153 ± 0.016 | 0.124 ± 0.017 | 0.556 ± 0.019 | 0.956 (1305) |
| qwen3b-instruct | 261 (39) | INJECT-ALL | 0.857 ± 0.014 | 0.236 ± 0.025 | 0.297 ± 0.023 | 0.349 ± 0.022 | 0.326 ± 0.023 | 1.000 ± 0.000 | 0.962 (1305) |
| qwen3b-instruct | 261 (39) | INJECT-PART | 0.700 ± 0.020 | 0.448 ± 0.033 | 0.103 ± 0.014 | 0.161 ± 0.015 | 0.116 ± 0.015 | 0.724 ± 0.010 | 0.966 (1305) |
| E006-S-s0 | 293 (7) | REAL | 0.539 ± 0.024 | 0.937 ± 0.064 | 0.184 ± 0.019 | 0.265 ± 0.019 | 0.212 ± 0.020 | 0.626 ± 0.017 | 0.992 (1465) |
| E006-S-s0 | 293 (7) | INJECT-ALL | 0.802 ± 0.017 | 0.351 ± 0.040 | 0.441 ± 0.025 | 0.528 ± 0.022 | 0.480 ± 0.025 | 1.000 ± 0.000 | 0.994 (1465) |
| E006-S-s0 | 293 (7) | INJECT-PART | 0.441 ± 0.023 | 0.930 ± 0.056 | 0.192 ± 0.018 | 0.291 ± 0.018 | 0.209 ± 0.019 | 0.791 ± 0.010 | 0.996 (1465) |
| E006-O-s0 | 296 (4) | REAL | 0.442 ± 0.026 | 1.232 ± 0.075 | 0.203 ± 0.020 | 0.292 ± 0.020 | 0.209 ± 0.020 | 0.695 ± 0.017 | 1.000 (1480) |
| E006-O-s0 | 296 (4) | INJECT-ALL | 0.743 ± 0.022 | 0.459 ± 0.046 | 0.458 ± 0.025 | 0.558 ± 0.023 | 0.469 ± 0.025 | 1.000 ± 0.000 | 1.000 (1480) |
| E006-O-s0 | 296 (4) | INJECT-PART | 0.328 ± 0.024 | 1.234 ± 0.067 | 0.249 ± 0.021 | 0.339 ± 0.020 | 0.258 ± 0.021 | 0.831 ± 0.011 | 0.999 (1480) |
| E007-N-s0 | 300 (0) | REAL | 0.685 ± 0.022 | 0.455 ± 0.038 | 0.228 ± 0.021 | 0.314 ± 0.020 | 0.237 ± 0.021 | 0.609 ± 0.017 | 1.000 (1500) |
| E007-N-s0 | 300 (0) | INJECT-ALL | 0.857 ± 0.016 | 0.191 ± 0.023 | 0.450 ± 0.025 | 0.548 ± 0.023 | 0.467 ± 0.025 | 1.000 ± 0.000 | 1.000 (1500) |
| E007-N-s0 | 300 (0) | INJECT-PART | 0.524 ± 0.023 | 0.623 ± 0.035 | 0.225 ± 0.020 | 0.315 ± 0.019 | 0.236 ± 0.020 | 0.779 ± 0.010 | 1.000 (1500) |
| qwen7b-instruct | 190 (110) | REAL | 0.674 ± 0.028 | 0.529 ± 0.054 | 0.207 ± 0.025 | 0.288 ± 0.025 | 0.223 ± 0.026 | 0.593 ± 0.022 | 0.998 (950) |
| qwen7b-instruct | 190 (110) | INJECT-ALL | 0.827 ± 0.021 | 0.258 ± 0.035 | 0.429 ± 0.030 | 0.524 ± 0.027 | 0.464 ± 0.031 | 1.000 ± 0.000 | 0.998 (950) |
| qwen7b-instruct | 190 (110) | INJECT-PART | 0.585 ± 0.029 | 0.603 ± 0.051 | 0.166 ± 0.022 | 0.258 ± 0.022 | 0.187 ± 0.023 | 0.755 ± 0.013 | 0.997 (950) |

Fork 1 evidence sensitivity, P(answer | INJECT-ALL) − P(answer | INJECT-PART) [95% bootstrap CI over questions]:

| model | sensitivity (all continuations) | parsed continuations only* |
|---|---|---|
| qwen3b-instruct | 0.158 [0.122, 0.193] (n 261) | 0.166 [0.131, 0.200] (n 261) |
| E006-S-s0 | 0.361 [0.315, 0.410] (n 293) | 0.365 [0.320, 0.415] (n 293) |
| E006-O-s0 | 0.414 [0.366, 0.469] (n 296) | 0.414 [0.366, 0.469] (n 296) |
| E007-N-s0 | 0.333 [0.290, 0.377] (n 300) | 0.333 [0.290, 0.377] (n 300) |
| qwen7b-instruct | 0.242 [0.190, 0.295] (n 190) | 0.242 [0.191, 0.295] (n 190) |

*per question, rates over the continuations with a closed <answer> in each branch; questions with none in a branch are dropped.

### Table B (fork 2, at the first search that covers a new hop)

| model | n q (skipped) | branch | P(search again at next decision) | mean further searches | strict acc | token-F1 | E001 acc | hops covered (share) | parse rate |
|---|---|---|---|---|---|---|---|---|---|
| qwen3b-instruct | 248 (52) | REAL | 0.241 ± 0.018 | 0.420 ± 0.037 | 0.116 ± 0.017 | 0.164 ± 0.018 | 0.138 ± 0.019 | 0.630 ± 0.014 | 0.953 (1240) |
| qwen3b-instruct | 248 (52) | DROP | 0.318 ± 0.020 | 0.556 ± 0.042 | 0.050 ± 0.011 | 0.086 ± 0.012 | 0.057 ± 0.012 | 0.173 ± 0.013 | 0.945 (1240) |
| E006-S-s0 | 287 (13) | REAL | 0.448 ± 0.025 | 0.911 ± 0.066 | 0.199 ± 0.020 | 0.281 ± 0.019 | 0.223 ± 0.020 | 0.679 ± 0.014 | 0.994 (1435) |
| E006-S-s0 | 287 (13) | DROP | 0.568 ± 0.023 | 1.142 ± 0.065 | 0.082 ± 0.012 | 0.154 ± 0.013 | 0.094 ± 0.013 | 0.300 ± 0.016 | 0.994 (1435) |
| E006-O-s0 | 292 (8) | REAL | 0.543 ± 0.025 | 1.187 ± 0.075 | 0.214 ± 0.020 | 0.302 ± 0.020 | 0.227 ± 0.021 | 0.734 ± 0.014 | 1.000 (1460) |
| E006-O-s0 | 292 (8) | DROP | 0.686 ± 0.023 | 1.656 ± 0.082 | 0.105 ± 0.014 | 0.174 ± 0.015 | 0.112 ± 0.014 | 0.386 ± 0.019 | 1.000 (1460) |
| E007-N-s0 | 294 (6) | REAL | 0.326 ± 0.023 | 0.507 ± 0.043 | 0.231 ± 0.021 | 0.322 ± 0.020 | 0.244 ± 0.022 | 0.666 ± 0.014 | 1.000 (1470) |
| E007-N-s0 | 294 (6) | DROP | 0.373 ± 0.023 | 0.603 ± 0.048 | 0.066 ± 0.011 | 0.163 ± 0.014 | 0.076 ± 0.012 | 0.172 ± 0.015 | 1.000 (1470) |
| qwen7b-instruct | 184 (116) | REAL | 0.332 ± 0.030 | 0.560 ± 0.060 | 0.218 ± 0.026 | 0.308 ± 0.026 | 0.236 ± 0.027 | 0.667 ± 0.017 | 0.999 (920) |
| qwen7b-instruct | 184 (116) | DROP | 0.491 ± 0.028 | 0.853 ± 0.066 | 0.111 ± 0.017 | 0.180 ± 0.018 | 0.133 ± 0.019 | 0.285 ± 0.020 | 0.992 (920) |

Fork 2 sensitivity, P(search | DROP) − P(search | REAL) [95% bootstrap CI over questions]:

| model | sensitivity (all continuations) | parsed continuations only* |
|---|---|---|
| qwen3b-instruct | 0.077 [0.040, 0.112] (n 248) | 0.072 [0.034, 0.109] (n 248) |
| E006-S-s0 | 0.120 [0.079, 0.162] (n 287) | 0.120 [0.080, 0.163] (n 287) |
| E006-O-s0 | 0.143 [0.099, 0.189] (n 292) | 0.143 [0.099, 0.189] (n 292) |
| E007-N-s0 | 0.047 [0.011, 0.082] (n 294) | 0.047 [0.011, 0.082] (n 294) |
| qwen7b-instruct | 0.160 [0.105, 0.210] (n 184) | 0.155 [0.101, 0.206] (n 184) |

### Table C (sensitivities by hop count; [95% bootstrap CI] (n questions))

| model | hops | fork 1: P(ans ∣ ALL) − P(ans ∣ PART) | fork 1, parsed only | fork 2: P(search ∣ DROP) − P(search ∣ REAL) | fork 2, parsed only |
|---|---|---|---|---|---|
| qwen3b-instruct | 2 | 0.167 [0.108, 0.235] (n 91) | 0.171 [0.115, 0.236] (n 91) | 0.143 [0.085, 0.205] (n 87) | 0.148 [0.092, 0.214] (n 87) |
| qwen3b-instruct | 3 | 0.148 [0.086, 0.205] (n 84) | 0.167 [0.107, 0.218] (n 84) | 0.053 [0.002, 0.104] (n 83) | 0.045 [-0.008, 0.105] (n 83) |
| qwen3b-instruct | 4 | 0.158 [0.088, 0.226] (n 86) | 0.159 [0.091, 0.225] (n 86) | 0.028 [-0.049, 0.100] (n 78) | 0.016 [-0.063, 0.087] (n 78) |
| E006-S-s0 | 2 | 0.278 [0.206, 0.350] (n 95) | 0.278 [0.206, 0.350] (n 95) | 0.174 [0.086, 0.262] (n 93) | 0.174 [0.086, 0.262] (n 93) |
| E006-S-s0 | 3 | 0.400 [0.317, 0.481] (n 99) | 0.403 [0.320, 0.486] (n 99) | 0.089 [0.016, 0.149] (n 99) | 0.091 [0.018, 0.152] (n 99) |
| E006-S-s0 | 4 | 0.402 [0.333, 0.477] (n 99) | 0.412 [0.337, 0.488] (n 99) | 0.099 [0.036, 0.158] (n 95) | 0.098 [0.036, 0.158] (n 95) |
| E006-O-s0 | 2 | 0.344 [0.249, 0.443] (n 97) | 0.344 [0.249, 0.443] (n 97) | 0.158 [0.067, 0.254] (n 96) | 0.158 [0.067, 0.254] (n 96) |
| E006-O-s0 | 3 | 0.477 [0.398, 0.560] (n 99) | 0.477 [0.398, 0.560] (n 99) | 0.178 [0.104, 0.251] (n 98) | 0.178 [0.104, 0.251] (n 98) |
| E006-O-s0 | 4 | 0.420 [0.332, 0.496] (n 100) | 0.420 [0.332, 0.496] (n 100) | 0.094 [0.031, 0.165] (n 98) | 0.094 [0.031, 0.165] (n 98) |
| E007-N-s0 | 2 | 0.280 [0.208, 0.358] (n 100) | 0.280 [0.208, 0.358] (n 100) | 0.047 [-0.010, 0.097] (n 97) | 0.047 [-0.010, 0.097] (n 97) |
| E007-N-s0 | 3 | 0.366 [0.302, 0.436] (n 100) | 0.366 [0.302, 0.436] (n 100) | 0.117 [0.048, 0.184] (n 99) | 0.117 [0.048, 0.184] (n 99) |
| E007-N-s0 | 4 | 0.352 [0.276, 0.422] (n 100) | 0.352 [0.276, 0.422] (n 100) | -0.024 [-0.086, 0.039] (n 98) | -0.024 [-0.086, 0.039] (n 98) |
| qwen7b-instruct | 2 | 0.115 [0.024, 0.212] (n 66) | 0.115 [0.026, 0.212] (n 66) | 0.216 [0.110, 0.316] (n 62) | 0.215 [0.110, 0.316] (n 62) |
| qwen7b-instruct | 3 | 0.308 [0.207, 0.410] (n 59) | 0.308 [0.207, 0.410] (n 59) | 0.154 [0.074, 0.239] (n 57) | 0.149 [0.064, 0.237] (n 57) |
| qwen7b-instruct | 4 | 0.311 [0.222, 0.397] (n 65) | 0.311 [0.225, 0.397] (n 65) | 0.111 [0.040, 0.182] (n 65) | 0.105 [0.034, 0.178] (n 65) |

Summary (facts):
- Fork 1 sensitivity, P(answer | INJECT-ALL) − P(answer | INJECT-PART), with 95% CI:
  - qwen3b-instruct: 0.158 [0.122, 0.193] (n 261)
  - E006-S-s0: 0.361 [0.315, 0.410] (n 293)
  - E006-O-s0: 0.414 [0.366, 0.469] (n 296)
  - E007-N-s0: 0.333 [0.290, 0.377] (n 300)
  - qwen7b-instruct: 0.242 [0.190, 0.295] (n 190)
- Fork 2 sensitivity, P(search | DROP) − P(search | REAL), with 95% CI:
  - qwen3b-instruct: 0.077 [0.040, 0.112] (n 248)
  - E006-S-s0: 0.120 [0.079, 0.162] (n 287)
  - E006-O-s0: 0.143 [0.099, 0.189] (n 292)
  - E007-N-s0: 0.047 [0.011, 0.082] (n 294)
  - qwen7b-instruct: 0.160 [0.105, 0.210] (n 184)
- On parsed continuations only, every sensitivity is within 0.008 of the all-continuation value.
- Strict accuracy, INJECT-ALL vs REAL (fork 1): 0.297 vs 0.110 for qwen3b-instruct, up to 0.458 vs 0.203 for E006-O-s0.
- INJECT-PART strict accuracy was within 0.046 of REAL for every model.
