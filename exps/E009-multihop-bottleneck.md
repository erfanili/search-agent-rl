# E009: Multi-hop bottleneck: the stopping decision, the queries, or the evidence?
Question: On MuSiQue, how much accuracy is lost to the model's own queries vs gold queries vs gold evidence at each search depth, and is "evidence sufficient" represented at each decision point, compared with how well the stop decision follows it?
Parent: E008

## Shared setup
- Data: E008 MuSiQue primary subset (fully_retrievable_alias). Use a fixed sample of 300 questions, 100 per hop count (seed 0), for Part A; use all 628 for Part B.
- Retrieval: closed corpus (port 8001), top-3, as in E008. Prefix caching off.
- Models: qwen3b-instruct, E006-S-s0 (hf/step_100), qwen7b-instruct. Prompt P2 unless noted.
- Correctness: strict rule and E001 rule, as in E008.

## Part A: forced depth with own queries, gold queries and gold evidence
For k = 0 … min(n_hops, 4), 5 samples per question, T=0.7:
 - OWN-k: exactly k searches with the model's own queries (exact:k), then a forced answer.
 - GOLDQ-k: exactly k searches, where the query of search i is replaced by the resolved gold sub-question of hop i (rewritten form from E008). The model still writes its <think> and the final answer. Log the model's own query text that was replaced.
 - GOLDDOC-k: no retrieval call; the <information> block of search i holds hop i's gold support paragraph(s) instead of retrieved passages. Everything else is as GOLDQ.
 - k = 0 is closed-book (shared by all three conditions).
 Also include each model's free (unforced) P2 accuracy and mean searches from E008, for reference.
 Per cell, report: accuracy, coverage per hop (alias and support rules), and for OWN-k the share of queries that are verbatim question copies or contain the earlier hop's gold answer.

## Part B: is sufficiency represented at decision points?
- Decision points: from E008 P2 rollouts, episodes 1–3 per question (628 questions), every point right before the model emits a <search> or <answer> tag. Rebuild each context exactly as generated.
- Labels at each point:
  (a) sufficient = a forced answer from that context is correct in ≥3 of 5 samples (T=0.7; reuse E008 Part C outputs where they exist, compute the rest)
  (b) n_covered = number of hops covered so far (alias rule)
  (c) next_hop_covered = the hop after the last covered one is already covered (binary)
- Signals at each point:
  - S4-probe: last-token hidden state (every 4th layer + the pre-registered layer: 24 for 3B, 20 for 7B), L2 logistic regression, nested 5-fold CV split BY QUESTION (all points of a question in the same fold).
  - S5-margin: log p(search) − log p(answer) at the token after "<", as in E003.
  - SC-context: agreement among the 5 forced answers (no gold), as in E003 S2.
  - Actual decision: stopped (answered) at this point or not.
- AUROC for label (a) for each signal, overall and within step index (d = 1, 2, 3+) and within n_hops. Report the number of sufficient points per cell, and flag cells with fewer than 30 positives.
- Regression of the actual stop decision on [step index, sufficient, S4-probe score]: report coefficients with question-level bootstrap CIs. This is the "habit vs state" test: does the step index or the state drive stopping?

## Also report (from E008, no new runs)
E008 Table C (misuse taxonomy) and Table D (coverage curve) for these 3 models under P2 and P2-MH, plus Spearman(n_search, n_hops) next to Spearman(n_search, need) for all 7 models.

## Pilot first
20 questions (mixed hop counts) × qwen3b-instruct: Part A GOLDQ-k and GOLDDOC-k for all k, and Part B feature extraction for 3 episodes. Report: 2 example GOLDQ and GOLDDOC episodes (full text), coverage under GOLDQ (expected ≥ 0.9 per hop, since these are retrievable), and the hidden-state shapes. Stop if GOLDQ coverage is below 0.85 or parse is below 0.95. Otherwise run everything without waiting for me.

## Output wanted
1. Table A: per model, rows = hop count (2/3/4), columns = accuracy at OWN-k / GOLDQ-k / GOLDDOC-k for each k, plus free accuracy. Plot accuracy against k with the three conditions as lines, one panel per hop count.
2. Table A2: gap decomposition at k = n_hops: (GOLDDOC − GOLDQ) = retrieval/ranking loss, (GOLDQ − OWN) = query-formation loss, (100 − GOLDDOC) = reading/reasoning loss.
3. Table B: AUROC for sufficient vs insufficient per signal (S4 best layer and fixed layer, S5, SC-context, actual decision), overall and within step index, per model.
4. Table B2: the habit-vs-state regression.
5. Table C: the E008 tables listed above.
6. Files: $DATA_ROOT/logs/E009/..., plus tidy CSVs for Parts A and B.

## Execution   ← you fill
### Setup (2026-11-28)
- Repo main 320f7a0 + unstaged changes (E007 / E008 / E009 scripts and cards). No shared code changed.
- Inputs: `$DATA_ROOT/data/e008_mh.jsonl`, `$DATA_ROOT/logs/E008/retrievability/flags.jsonl` (628 primary questions: 257 / 232 / 139 of 2 / 3 / 4 hops), E008 P2 rollouts (free accuracy), E008 labels and tables (Table C). Closed-corpus server port 8001 (pid 2586567, 21,100 paragraphs), the one used in E008.
- Checkpoint: `$DATA_ROOT/logs/E006/E006-S-s0/hf/step_100` (LOAD_OK.json present); qwen3b-instruct and qwen7b-instruct from the HF cache.
- Question sets (`E009_data.py`, `$DATA_ROOT/logs/E009/`): `ids_partB.txt` (628), `ids_partA.txt` (300; `random.Random(0).sample` of 100 per hop count from sorted ids), `pilot_ids.txt` (20 of the Part A ids, 7 / 7 / 6 of 2 / 3 / 4 hops, `random.Random(1)`).
- Scripts: `scripts/exp/E009_common.py`, `E009_data.py`, `E009_partA.py`, `E009_rollout.py`, `E009_points.py`, `E009_hidden.py`, `E009_tables.py`, `E009_pilot.sh`, `E009_pilot_summary.py`, `E009_run.sh`, `E009_retrieval_watchdog.sh` (a copy of E008's, logging to `logs/E009/`).

### Decisions (Erfan, 2026-11-28, answers to questions before the run)
1. Part B contexts: E008 saved token ids for episode 1 only, and re-tokenizing the logged text reproduced episode 1 exactly in only 748 / 794 / 780 of 900 questions (qwen3b-instruct / E006-S-s0 / qwen7b-instruct). So the E008 P2 rollouts were **rerun** for the 3 models on the 628 questions (3 episodes per question, ids saved; `E009_rollout.py`, E008 settings and seed formula). Part B uses these new episodes, not the E008 ones.
2. Decision point = right before the model emits the tag: the start of the token holding the tag's "<" (not the turn start used in E008 Part C). Forced answers and sufficiency are recomputed there, so E008 Part C outputs are not reused.
3. GOLDQ / GOLDDOC: the model's own query is sampled and logged, then replaced **in the context** by the gold sub-question before `</search>` (the model's whitespace kept).

### Implementation choices
- "Episodes 1–3" = samples 0, 1, 2.
- Part A: max_turns 6, exact:k (k = 0: exact:0, the environment writes `<answer>`), 4,096-token episode, 500-token observations, md5 seed per (id, cond, k, sample, turn). GOLDDOC's `<information>` block holds the closed-corpus document `support_doc_id` in the server's format (one paragraph per hop). The pilot also ran OWN-k, to exercise the full Part A code.
- Label (c) next_hop_covered: the card's wording ("the hop after the last covered one is already covered") cannot be true as written. Implemented as "hop d is already covered before the point", where hop d is the hop a d-th search in hop order would target; missing when d > n_hops. It is stored in points.jsonl and partB_points.csv; no requested table uses it.
- Points where the environment wrote the tag (max:6 reached) are kept with forced = 1, but excluded from Table B and B2.
- S4 best layer = the layer with the highest out-of-fold AUROC (as E003). S4 fixed = layer 24 (3B) / 20 (7B). Probe CV: outer and inner StratifiedGroupKFold(5) by question.
- B2: an unpenalized logistic regression of stop on [d, sufficient, z-scored out-of-fold logit of the fixed-layer probe], 1,000 question bootstraps.
- S5 sign: AUROC uses −margin, so that a higher score means answer, i.e. sufficient is the positive class.
### Pilot (2026-11-28 06:38–06:50; GPUs 4–5; `$DATA_ROOT/logs/E009/pilot/`, summary.md with the full example episodes)
- 20 questions × qwen3b-instruct. Part A (CB, OWN, GOLDQ, GOLDDOC, all k): 708.6 s. Part B rollouts (3 episodes) 06:39, points 06:41, hidden 06:41.
- Part A parse rate is 1.000 in every condition, and n_search = k in every episode.
- Coverage per hop position (cells with k = n_hops; alias / support rule):

| cond | hop 1 | hop 2 | hop 3 | hop 4 |
|---|---|---|---|---|
| GOLDQ | 1.000 / 1.000 (100) | 1.000 / 0.850 (100) | 1.000 / 1.000 (65) | 1.000 / 1.000 (30) |
| GOLDDOC | 1.000 / 1.000 (100) | 1.000 / 1.000 (100) | 1.000 / 1.000 (65) | 1.000 / 1.000 (30) |
| OWN | 0.870 / 0.730 (100) | 0.760 / 0.370 (100) | 0.723 / 0.431 (65) | 0.733 / 0.600 (30) |

- Strict accuracy, pooled over k: CB 0.040, OWN 0.095, GOLDQ 0.102, GOLDDOC 0.142 (100 / 295 / 295 / 295 episodes).
- Part B: 60 episodes (parse 1.000, mean searches 0.33) give 80 decision points (forced 0; "<" merged with the previous token 1). By d: 60 / 16 / 3 / 1 at d = 1 / 2 / 3 / 4. 6 points are sufficient; forced-answer parse is 1.000.
- Hidden states: H shape [80, 9, 2048] (points × layers × hidden), layers 4, 8, …, 36; S5 computed at all 80 points. S5 sign matched the action at every point (60 answer points with S5 < 0, 20 search points with S5 > 0).
- Stop checks: GOLDQ alias coverage ≥ 0.85 at every hop position, parse ≥ 0.95, so the pilot passed. GOLDQ hop-2 support-rule coverage is 0.850; the stop rule was applied to the alias rule. The full queue was launched without waiting (card).

### Full run
- Queue started 2026-11-28 06:50:17 (`E009_run.sh`, GPUs 4–7). Retrieval watchdog `E009_retrieval_watchdog.sh` running since 06:37:51.
- All 15 jobs exited 0 on the first attempt. Queue finished at 11:40:23 and the tables at 11:52:27. The retrieval watchdog logged no restarts (`retrieval_restarts.jsonl` is empty) and stopped at 11:52:28.
- Wall time per job (GPU):

| model | Part A | B rollouts | B points | B hidden |
|---|---|---|---|---|
| qwen3b-instruct | 10,102 s (4) | 395 s (5) | 2,120 s (7) | 286 s (5) |
| E006-S-s0 | 9,435 s (5) | 875 s (7) | 5,606 s (7) | 717 s (7) |
| qwen7b-instruct | 17,346 s (6) | 604 s (4) | 4,630 s (7) | 554 s (5) |

- Part B decision points: 2,711 / 5,100 / 2,815 (qwen3b-instruct / E006-S-s0 / qwen7b-instruct). Of these, 3 / 81 / 9 were forced (the environment wrote the tag) and excluded from B and B2. S5 was computed at every non-forced point. H shapes: [2711, 9, 2048], [5100, 9, 2048], [2815, 7, 3584].
- Outputs: `$DATA_ROOT/logs/E009/`: `e009_tables.md` (all tables), `partA_episodes.csv`, `partB_points.csv`, `partA_<model>.png`, `partA/<model>/`, `partB/<model>/`, `launch.log`, `tables.log`. Total 1.2 GB.
- After the run, the checkpoint `$DATA_ROOT/logs/E006/E006-S-s0/hf/step_100` is still present, including LOAD_OK.json.
- Commit: main 320f7a0, unstaged changes; no shared code changed.

## Result      ← you fill (facts only)
Full tables are in `$DATA_ROOT/logs/E009/e009_tables.md`. Table A (E001 rule), A3 and C1–C3 appear only there. Accuracy is % ± SE over questions; Part A has n = 100 questions per hop count.

### Table A (strict rule; accuracy % at OWN-k / GOLDQ-k / GOLDDOC-k; k = 0 closed book)

| model | hops | n q | k = 0 (CB) | k = 1 OWN / GOLDQ / GOLDDOC | k = 2 OWN / GOLDQ / GOLDDOC | k = 3 OWN / GOLDQ / GOLDDOC | k = 4 OWN / GOLDQ / GOLDDOC | free P2 acc (E008) | free P2 mean searches |
|---|---|---|---|---|---|---|---|---|---|
| qwen3b-instruct | 2 | 100 | 4.6 ± 1.5 | 13.2 ± 2.6 / 10.0 ± 2.5 / 7.2 ± 2.0 | 21.6 ± 2.9 / 45.2 ± 3.9 / 56.2 ± 4.1 | — | — | 11.0 ± 2.3 | 0.47 |
| qwen3b-instruct | 3 | 100 | 2.0 ± 1.1 | 6.4 ± 1.6 / 1.8 ± 0.8 / 3.2 ± 1.3 | 7.2 ± 1.7 / 3.4 ± 1.3 / 3.4 ± 1.1 | 5.8 ± 1.4 / 24.4 ± 3.3 / 32.0 ± 3.6 | — | 3.8 ± 1.0 | 0.46 |
| qwen3b-instruct | 4 | 100 | 2.2 ± 0.8 | 4.2 ± 1.3 / 1.4 ± 0.7 / 0.6 ± 0.3 | 6.2 ± 1.7 / 1.6 ± 0.7 / 1.4 ± 0.5 | 8.4 ± 1.9 / 2.6 ± 0.8 / 3.0 ± 1.0 | 7.4 ± 1.6 / 22.2 ± 3.3 / 34.8 ± 3.6 | 4.4 ± 1.4 | 0.45 |
| E006-S-s0 | 2 | 100 | 4.8 ± 1.6 | 22.8 ± 3.7 / 12.4 ± 2.9 / 10.6 ± 2.6 | 36.6 ± 3.9 / 56.4 ± 4.2 / 63.4 ± 4.1 | — | — | 28.2 ± 3.7 | 1.19 |
| E006-S-s0 | 3 | 100 | 1.4 ± 0.7 | 5.6 ± 1.5 / 3.0 ± 1.3 / 1.8 ± 0.9 | 14.8 ± 2.5 / 5.4 ± 1.8 / 4.8 ± 1.7 | 12.6 ± 2.3 / 35.0 ± 4.0 / 38.0 ± 4.0 | — | 10.6 ± 2.3 | 2.07 |
| E006-S-s0 | 4 | 100 | 1.4 ± 0.6 | 8.0 ± 1.9 / 2.4 ± 1.1 / 1.6 ± 0.8 | 13.4 ± 2.7 / 2.2 ± 0.8 / 2.0 ± 0.8 | 14.6 ± 2.5 / 6.0 ± 1.5 / 7.4 ± 1.8 | 11.6 ± 2.3 / 29.4 ± 3.7 / 43.2 ± 3.9 | 12.0 ± 2.4 | 2.03 |
| qwen7b-instruct | 2 | 100 | 9.8 ± 2.9 | 25.2 ± 3.8 / 14.8 ± 3.1 / 9.6 ± 2.5 | 41.0 ± 4.0 / 58.6 ± 4.3 / 65.4 ± 4.0 | — | — | 16.2 ± 3.1 | 0.36 |
| qwen7b-instruct | 3 | 100 | 0.8 ± 0.6 | 12.4 ± 2.3 / 2.8 ± 1.1 / 2.8 ± 1.2 | 17.2 ± 2.8 / 5.2 ± 1.8 / 3.6 ± 1.2 | 18.8 ± 3.1 / 30.6 ± 4.0 / 38.4 ± 4.1 | — | 4.8 ± 1.2 | 0.45 |
| qwen7b-instruct | 4 | 100 | 5.4 ± 1.9 | 11.2 ± 2.3 / 2.0 ± 0.8 / 1.0 ± 0.5 | 15.0 ± 2.8 / 1.0 ± 0.4 / 0.8 ± 0.4 | 17.2 ± 2.9 / 5.0 ± 1.4 / 4.2 ± 1.1 | 16.0 ± 2.9 / 29.4 ± 3.7 / 41.4 ± 4.2 | 10.4 ± 2.4 | 0.71 |

### Table A2 (gap decomposition at k = n_hops; strict rule; percentage points, paired per question)

| model | hops | n q | OWN | GOLDQ | GOLDDOC | GOLDDOC − GOLDQ (retrieval / ranking) | GOLDQ − OWN (query formation) | 100 − GOLDDOC (reading / reasoning) |
|---|---|---|---|---|---|---|---|---|
| qwen3b-instruct | 2 | 100 | 21.6 ± 2.9 | 45.2 ± 3.9 | 56.2 ± 4.1 | 11.0 ± 2.9 | 23.6 ± 3.5 | 43.8 ± 4.1 |
| qwen3b-instruct | 3 | 100 | 5.8 ± 1.4 | 24.4 ± 3.3 | 32.0 ± 3.6 | 7.6 ± 2.4 | 18.6 ± 3.3 | 68.0 ± 3.6 |
| qwen3b-instruct | 4 | 100 | 7.4 ± 1.6 | 22.2 ± 3.3 | 34.8 ± 3.6 | 12.6 ± 2.5 | 14.8 ± 2.9 | 65.2 ± 3.6 |
| qwen3b-instruct | all | 300 | 11.6 ± 1.3 | 30.6 ± 2.1 | 41.0 ± 2.3 | 10.4 ± 1.5 | 19.0 ± 1.9 | 59.0 ± 2.3 |
| E006-S-s0 | 2 | 100 | 36.6 ± 3.9 | 56.4 ± 4.2 | 63.4 ± 4.1 | 7.0 ± 2.9 | 19.8 ± 3.4 | 36.6 ± 4.1 |
| E006-S-s0 | 3 | 100 | 12.6 ± 2.3 | 35.0 ± 4.0 | 38.0 ± 4.0 | 3.0 ± 2.4 | 22.4 ± 3.4 | 62.0 ± 4.0 |
| E006-S-s0 | 4 | 100 | 11.6 ± 2.3 | 29.4 ± 3.7 | 43.2 ± 3.9 | 13.8 ± 2.8 | 17.8 ± 2.7 | 56.8 ± 3.9 |
| E006-S-s0 | all | 300 | 20.3 ± 1.8 | 40.3 ± 2.4 | 48.2 ± 2.4 | 7.9 ± 1.6 | 20.0 ± 1.8 | 51.8 ± 2.4 |
| qwen7b-instruct | 2 | 100 | 41.0 ± 4.0 | 58.6 ± 4.3 | 65.4 ± 4.0 | 6.8 ± 3.4 | 17.6 ± 3.7 | 34.6 ± 4.0 |
| qwen7b-instruct | 3 | 100 | 18.8 ± 3.1 | 30.6 ± 4.0 | 38.4 ± 4.1 | 7.8 ± 3.0 | 11.8 ± 3.8 | 61.6 ± 4.1 |
| qwen7b-instruct | 4 | 100 | 16.0 ± 2.9 | 29.4 ± 3.7 | 41.4 ± 4.2 | 12.0 ± 2.8 | 13.4 ± 3.0 | 58.6 ± 4.2 |
| qwen7b-instruct | all | 300 | 25.3 ± 2.0 | 39.5 ± 2.4 | 48.4 ± 2.5 | 8.9 ± 1.8 | 14.3 ± 2.0 | 51.6 ± 2.5 |

### Table B (AUROC, sufficient = positive; non-forced decision points; [95% CI] (n sufficient / n insufficient); † < 30 sufficient)

| model | stratum | n points | n sufficient | S4 best layer | S4 fixed layer | S5 −margin | SC-context | actual stop |
|---|---|---|---|---|---|---|---|---|
| qwen3b-instruct | all | 2708 | 135 | 0.880 [0.852, 0.907] (135/2573) | 0.880 [0.852, 0.904] (135/2573) | 0.685 [0.636, 0.732] (135/2573) | 0.809 [0.780, 0.836] (135/2573) | 0.608 [0.580, 0.636] (135/2573) |
| qwen3b-instruct | d = 1 | 1884 | 52 | 0.855 [0.813, 0.899] (52/1832) | 0.868 [0.835, 0.901] (52/1832) | 0.581 [0.499, 0.665] (52/1832) | 0.815 [0.764, 0.858] (52/1832) | 0.546 [0.488, 0.603] (52/1832) |
| qwen3b-instruct | d = 2 | 604 | 62 | 0.841 [0.789, 0.887] (62/542) | 0.832 [0.778, 0.880] (62/542) | 0.799 [0.737, 0.856] (62/542) | 0.799 [0.757, 0.836] (62/542) | 0.614 [0.584, 0.640] (62/542) |
| qwen3b-instruct | d = 3+ | 220 | 21 | 0.911 [0.864, 0.949] (21/199) † | 0.898 [0.848, 0.939] (21/199) † | 0.846 [0.764, 0.917] (21/199) † | 0.753 [0.675, 0.817] (21/199) † | 0.750 [0.691, 0.802] (21/199) † |
| qwen3b-instruct | 2 hops | 1102 | 80 | 0.878 [0.840, 0.910] (80/1022) | 0.885 [0.853, 0.913] (80/1022) | 0.708 [0.652, 0.763] (80/1022) | 0.799 [0.761, 0.836] (80/1022) | 0.612 [0.572, 0.647] (80/1022) |
| qwen3b-instruct | 3 hops | 998 | 36 | 0.857 [0.785, 0.909] (36/962) | 0.849 [0.775, 0.900] (36/962) | 0.613 [0.522, 0.698] (36/962) | 0.815 [0.747, 0.869] (36/962) | 0.594 [0.527, 0.647] (36/962) |
| qwen3b-instruct | 4 hops | 608 | 19 | 0.888 [0.793, 0.964] (19/589) † | 0.885 [0.796, 0.952] (19/589) † | 0.692 [0.558, 0.810] (19/589) † | 0.820 [0.770, 0.865] (19/589) † | 0.614 [0.530, 0.675] (19/589) † |
| qwen3b-instruct | S4 AUROC by layer (overall) | | | L4 0.849, L8 0.860, L12 0.866, L16 0.865, L20 0.865, L24 0.880, L28 0.880, L32 0.874, L36 0.868 | | | | |
| E006-S-s0 | all | 5019 | 344 | 0.843 [0.826, 0.861] (344/4675) | 0.843 [0.826, 0.861] (344/4675) | 0.818 [0.798, 0.839] (344/4675) | 0.779 [0.765, 0.794] (344/4675) | 0.772 [0.754, 0.793] (344/4675) |
| E006-S-s0 | d = 1 | 1884 | 52 | 0.917 [0.878, 0.947] (52/1832) | 0.917 [0.878, 0.947] (52/1832) | 0.829 [0.753, 0.899] (52/1832) | 0.833 [0.800, 0.860] (52/1832) | 0.828 [0.763, 0.885] (52/1832) |
| E006-S-s0 | d = 2 | 1710 | 172 | 0.773 [0.734, 0.805] (172/1538) | 0.773 [0.734, 0.805] (172/1538) | 0.742 [0.706, 0.773] (172/1538) | 0.707 [0.682, 0.728] (172/1538) | 0.686 [0.659, 0.709] (172/1538) |
| E006-S-s0 | d = 3+ | 1425 | 120 | 0.810 [0.769, 0.848] (120/1305) | 0.810 [0.769, 0.848] (120/1305) | 0.797 [0.752, 0.837] (120/1305) | 0.807 [0.786, 0.827] (120/1305) | 0.727 [0.693, 0.758] (120/1305) |
| E006-S-s0 | 2 hops | 1758 | 172 | 0.827 [0.802, 0.851] (172/1586) | 0.827 [0.802, 0.851] (172/1586) | 0.811 [0.781, 0.838] (172/1586) | 0.724 [0.699, 0.748] (172/1586) | 0.777 [0.754, 0.800] (172/1586) |
| E006-S-s0 | 3 hops | 1990 | 107 | 0.856 [0.819, 0.890] (107/1883) | 0.856 [0.819, 0.890] (107/1883) | 0.812 [0.771, 0.850] (107/1883) | 0.798 [0.771, 0.821] (107/1883) | 0.769 [0.730, 0.805] (107/1883) |
| E006-S-s0 | 4 hops | 1271 | 65 | 0.798 [0.745, 0.852] (65/1206) | 0.798 [0.745, 0.852] (65/1206) | 0.782 [0.731, 0.834] (65/1206) | 0.826 [0.804, 0.845] (65/1206) | 0.730 [0.674, 0.785] (65/1206) |
| E006-S-s0 | S4 AUROC by layer (overall) | | | L4 0.837, L8 0.833, L12 0.831, L16 0.829, L20 0.839, L24 0.843, L28 0.841, L32 0.839, L36 0.841 | | | | |
| qwen7b-instruct | all | 2806 | 227 | 0.850 [0.824, 0.877] (227/2579) | 0.802 [0.771, 0.835] (227/2579) | 0.716 [0.676, 0.758] (227/2579) | 0.801 [0.781, 0.820] (227/2579) | 0.592 [0.566, 0.618] (227/2579) |
| qwen7b-instruct | d = 1 | 1884 | 103 | 0.860 [0.821, 0.896] (103/1781) | 0.769 [0.719, 0.820] (103/1781) | 0.631 [0.570, 0.688] (103/1781) | 0.826 [0.800, 0.848] (103/1781) | 0.546 [0.504, 0.587] (103/1781) |
| qwen7b-instruct | d = 2 | 567 | 80 | 0.782 [0.725, 0.836] (80/487) | 0.791 [0.738, 0.841] (80/487) | 0.706 [0.642, 0.767] (80/487) | 0.720 [0.683, 0.760] (80/487) | 0.640 [0.599, 0.680] (80/487) |
| qwen7b-instruct | d = 3+ | 355 | 44 | 0.835 [0.758, 0.903] (44/311) | 0.802 [0.718, 0.871] (44/311) | 0.813 [0.719, 0.891] (44/311) | 0.760 [0.707, 0.815] (44/311) | 0.691 [0.637, 0.742] (44/311) |
| qwen7b-instruct | 2 hops | 1051 | 131 | 0.863 [0.829, 0.892] (131/920) | 0.809 [0.764, 0.851] (131/920) | 0.726 [0.665, 0.780] (131/920) | 0.821 [0.796, 0.846] (131/920) | 0.557 [0.521, 0.592] (131/920) |
| qwen7b-instruct | 3 hops | 1049 | 59 | 0.877 [0.828, 0.913] (59/990) | 0.829 [0.773, 0.875] (59/990) | 0.711 [0.630, 0.786] (59/990) | 0.791 [0.753, 0.826] (59/990) | 0.599 [0.553, 0.645] (59/990) |
| qwen7b-instruct | 4 hops | 706 | 37 | 0.758 [0.676, 0.830] (37/669) | 0.702 [0.624, 0.773] (37/669) | 0.698 [0.606, 0.779] (37/669) | 0.779 [0.727, 0.823] (37/669) | 0.635 [0.568, 0.691] (37/669) |
| qwen7b-instruct | S4 AUROC by layer (overall) | | | L4 0.724, L8 0.759, L12 0.742, L16 0.770, L20 0.802, L24 0.842, L28 0.850 | | | | |

### Table B2 (habit vs state: logistic regression of stop on [d, sufficient, S4 fixed-layer score (z)]; 95% CI over 1,000 question bootstraps)

| model | n points | n questions | P(stop) | intercept | d (per step) | sufficient | S4 score (per SD) | bootstrap fits |
|---|---|---|---|---|---|---|---|---|
| qwen3b-instruct | 2708 | 628 | 0.684 | 1.166 [0.957, 1.359] | -0.295 [-0.408, -0.171] | 1.095 [0.641, 1.772] | 0.267 [0.178, 0.355] | 1000 |
| E006-S-s0 | 5019 | 628 | 0.356 | -2.694 [-3.028, -2.388] | 0.414 [0.310, 0.530] | 0.411 [0.015, 0.847] | 4.491 [4.193, 4.838] | 1000 |
| qwen7b-instruct | 2806 | 628 | 0.667 | 1.177 [0.981, 1.389] | -0.308 [-0.387, -0.226] | 0.548 [0.111, 1.163] | 0.511 [0.408, 0.612] | 1000 |

Summary (facts):
- At k = n_hops, pooled over 300 questions (strict rule), OWN / GOLDQ / GOLDDOC accuracy was:
  - qwen3b-instruct: 11.6 / 30.6 / 41.0
  - E006-S-s0: 20.3 / 40.3 / 48.2
  - qwen7b-instruct: 25.3 / 39.5 / 48.4

  SE is 1.3–2.5 throughout.
- Pooled gaps per model (GOLDQ − OWN; GOLDDOC − GOLDQ; 100 − GOLDDOC):
  - qwen3b-instruct: 19.0 ± 1.9; 10.4 ± 1.5; 59.0 ± 2.3
  - E006-S-s0: 20.0 ± 1.8; 7.9 ± 1.6; 51.8 ± 2.4
  - qwen7b-instruct: 14.3 ± 2.0; 8.9 ± 1.8; 51.6 ± 2.5
- For k < n_hops, GOLDQ and GOLDDOC accuracy were at or below OWN in every model and hop count.
- Sufficient points: 135 / 2,708, 344 / 5,019 and 227 / 2,806.
- Overall AUROC for sufficient (S4 best; S5; SC-context; actual stop):
  - qwen3b-instruct: 0.880; 0.685; 0.809; 0.608
  - E006-S-s0: 0.843; 0.818; 0.779; 0.772
  - qwen7b-instruct: 0.850; 0.716; 0.801; 0.592
- Strata with fewer than 30 sufficient points: qwen3b-instruct at d = 3+ (21) and at 4 hops (19).
- The d = 1 sufficient counts are 52 for both qwen3b-instruct and E006-S-s0. This was checked: the point sets differ, and only 24 points are sufficient for both models.
- Table B2 coefficients (95% CI):
  - The d coefficient was negative for both instruct models: −0.295 [−0.408, −0.171] for qwen3b-instruct and −0.308 [−0.387, −0.226] for qwen7b-instruct.
  - It was positive for E006-S-s0: 0.414 [0.310, 0.530].
  - The S4 coefficient per SD for E006-S-s0 was 4.491 [4.193, 4.838], against 0.267 for qwen3b-instruct and 0.511 for qwen7b-instruct.

## Follow-up 1 (Erfan, 2026-11-28, verbatim)
Quick E009 follow-up (no rollouts; existing contexts):
1. Table B2 robustness: recompute S4 and the regression with hidden states taken (a) at the last token of the preceding </information> block (or the end of the question for d = 1), and (b) using qwen3b-instruct's fixed-layer probe applied to E006-S-s0's states. Report the AUROC and the coefficients side by side with the current ones.
2. Lenient scoring for Table A2: add token-F1 and the E001 rule at k = n_hops, so we can see how much of the "reading" loss is the strict metric.

### Follow-up 1: Execution
- 2026-11-28, from 12:55 to 13:31. No rollouts or generation. Repo main 320f7a0 with unstaged changes. New scripts: `scripts/exp/E009_hidden_info.py` and `scripts/exp/E009_followup1.py`.
- Hidden states at position (a), with `E009_hidden_info.py` (forward passes per model; wall time; GPU):
  - qwen3b-instruct: 1,455 passes; 165 s; GPU 4
  - E006-S-s0: 3,844 passes; 572 s; GPU 5
  - qwen7b-instruct: 1,559 passes; 364 s; GPU 6

  Output goes to `partB/<model>/hidden_info.npz`. The tables are at `$DATA_ROOT/logs/E009/followup1/followup1_tables.md`.
- Implementation choices:
  - Position (a), d ≥ 2: the last token of the (d−1)-th `<information>` environment segment. In Qwen's tokenizer, the `>` of `</information>` is merged with the following "\n\n" into one token.
  - Position (a), d = 1: the last prompt token, which ends with the chat template's `<|im_start|>assistant\n`, i.e. where the model starts writing. Because of this, at d = 1 all 3 episodes of a question share the same state.
  - Transfer (b): qwen3b-instruct's L24 probe (StandardScaler + LogisticRegressionCV) is fit on all its non-forced points. C is chosen by 5-fold StratifiedGroupKFold grouped by question. The probe is applied unchanged to E006-S-s0's L24 states, and its logit is the score. This is done at both positions. Both models answer the same 628 questions, and each uses its own labels.
  - Token-F1: `agent.qa_metrics.token_f1` on the parsed answer, against the row's `answers`. An episode with no parsed answer scores 0.
- Check: the "tag" rows reproduce the original Table B and B2 values exactly.
- Correction to the earlier E009 report: qwen3b-instruct's S4 best layer is L28, not L24. Both score 0.880 to three decimals; `partB_points.csv` records 28.

### Follow-up 1: Result (facts only)
#### 1a. S4 AUROC for sufficient (non-forced points; [95% CI] (n sufficient / n insufficient); † < 30 sufficient)
pos: tag = current (right before the tag's "<"); info = last token of the preceding </information> (d = 1: last prompt token).

| model | pos | probe | all | d = 1 | d = 2 | d = 3+ |
|---|---|---|---|---|---|---|
| qwen3b-instruct | tag | own probe, best L28 | 0.880 [0.852, 0.907] (135/2573) | 0.855 [0.813, 0.899] (52/1832) | 0.841 [0.789, 0.887] (62/542) | 0.911 [0.864, 0.949] (21/199) † |
| qwen3b-instruct | tag | own probe, fixed L24 | 0.880 [0.852, 0.904] (135/2573) | 0.868 [0.835, 0.901] (52/1832) | 0.832 [0.778, 0.880] (62/542) | 0.898 [0.848, 0.939] (21/199) † |
| qwen3b-instruct | info | own probe, best L32 | 0.864 [0.830, 0.892] (135/2573) | 0.846 [0.785, 0.905] (52/1832) | 0.812 [0.757, 0.863] (62/542) | 0.861 [0.775, 0.932] (21/199) † |
| qwen3b-instruct | info | own probe, fixed L24 | 0.860 [0.828, 0.887] (135/2573) | 0.848 [0.797, 0.894] (52/1832) | 0.823 [0.769, 0.871] (62/542) | 0.838 [0.756, 0.908] (21/199) † |
| E006-S-s0 | tag | own probe, best L24 | 0.843 [0.826, 0.861] (344/4675) | 0.917 [0.878, 0.947] (52/1832) | 0.773 [0.734, 0.805] (172/1538) | 0.810 [0.769, 0.848] (120/1305) |
| E006-S-s0 | tag | own probe, fixed L24 | 0.843 [0.826, 0.861] (344/4675) | 0.917 [0.878, 0.947] (52/1832) | 0.773 [0.734, 0.805] (172/1538) | 0.810 [0.769, 0.848] (120/1305) |
| E006-S-s0 | tag | qwen3b-instruct L24 probe (transfer) | 0.826 [0.808, 0.844] (344/4675) | 0.909 [0.872, 0.939] (52/1832) | 0.758 [0.722, 0.790] (172/1538) | 0.807 [0.765, 0.846] (120/1305) |
| E006-S-s0 | info | own probe, best L36 | 0.834 [0.815, 0.854] (344/4675) | 0.897 [0.847, 0.936] (52/1832) | 0.791 [0.755, 0.821] (172/1538) | 0.766 [0.719, 0.809] (120/1305) |
| E006-S-s0 | info | own probe, fixed L24 | 0.830 [0.808, 0.850] (344/4675) | 0.884 [0.848, 0.918] (52/1832) | 0.800 [0.763, 0.832] (172/1538) | 0.795 [0.749, 0.839] (120/1305) |
| E006-S-s0 | info | qwen3b-instruct L24 probe (transfer) | 0.825 [0.804, 0.844] (344/4675) | 0.935 [0.906, 0.957] (52/1832) | 0.794 [0.759, 0.824] (172/1538) | 0.770 [0.729, 0.811] (120/1305) |
| qwen7b-instruct | tag | own probe, best L28 | 0.850 [0.824, 0.877] (227/2579) | 0.860 [0.821, 0.896] (103/1781) | 0.782 [0.725, 0.836] (80/487) | 0.835 [0.758, 0.903] (44/311) |
| qwen7b-instruct | tag | own probe, fixed L20 | 0.802 [0.771, 0.835] (227/2579) | 0.769 [0.719, 0.820] (103/1781) | 0.791 [0.738, 0.841] (80/487) | 0.802 [0.718, 0.871] (44/311) |
| qwen7b-instruct | info | own probe, best L28 | 0.854 [0.828, 0.879] (227/2579) | 0.869 [0.828, 0.909] (103/1781) | 0.768 [0.709, 0.827] (80/487) | 0.813 [0.736, 0.881] (44/311) |
| qwen7b-instruct | info | own probe, fixed L20 | 0.817 [0.787, 0.846] (227/2579) | 0.784 [0.735, 0.833] (103/1781) | 0.805 [0.754, 0.858] (80/487) | 0.825 [0.749, 0.894] (44/311) |

S4 out-of-fold AUROC by layer (overall):

| model | pos | AUROC by layer |
|---|---|---|
| qwen3b-instruct | tag | L4 0.849, L8 0.860, L12 0.866, L16 0.865, L20 0.865, L24 0.880, L28 0.880, L32 0.874, L36 0.868 |
| qwen3b-instruct | info | L4 0.680, L8 0.701, L12 0.744, L16 0.741, L20 0.791, L24 0.860, L28 0.859, L32 0.864, L36 0.858 |
| E006-S-s0 | tag | L4 0.837, L8 0.833, L12 0.831, L16 0.829, L20 0.839, L24 0.843, L28 0.841, L32 0.839, L36 0.841 |
| E006-S-s0 | info | L4 0.762, L8 0.726, L12 0.760, L16 0.749, L20 0.759, L24 0.830, L28 0.831, L32 0.823, L36 0.834 |
| qwen7b-instruct | tag | L4 0.724, L8 0.759, L12 0.742, L16 0.770, L20 0.802, L24 0.842, L28 0.850 |
| qwen7b-instruct | info | L4 0.627, L8 0.690, L12 0.701, L16 0.694, L20 0.817, L24 0.815, L28 0.854 |

#### 1b. Table B2 variants (logistic regression of stop on [d, sufficient, S4 score (z)]; 95% CI over 1,000 question bootstraps)

| model | pos | probe | n points | intercept | d (per step) | sufficient | S4 score (per SD) |
|---|---|---|---|---|---|---|---|
| qwen3b-instruct | tag | own probe, fixed L24 | 2708 | 1.166 [0.957, 1.359] | -0.295 [-0.408, -0.171] | 1.095 [0.641, 1.772] | 0.267 [0.178, 0.355] |
| qwen3b-instruct | info | own probe, fixed L24 | 2708 | 1.194 [1.001, 1.399] | -0.310 [-0.425, -0.188] | 1.032 [0.603, 1.689] | 0.316 [0.224, 0.408] |
| E006-S-s0 | tag | own probe, fixed L24 | 5019 | -2.694 [-3.028, -2.388] | 0.414 [0.310, 0.530] | 0.411 [0.015, 0.847] | 4.491 [4.193, 4.838] |
| E006-S-s0 | tag | qwen3b-instruct L24 probe (transfer) | 5019 | -1.470 [-1.757, -1.224] | 0.192 [0.101, 0.291] | 1.080 [0.584, 1.558] | 3.522 [3.297, 3.808] |
| E006-S-s0 | info | own probe, fixed L24 | 5019 | -1.616 [-1.791, -1.456] | 0.328 [0.259, 0.403] | 1.676 [1.278, 2.191] | 1.394 [1.269, 1.536] |
| E006-S-s0 | info | qwen3b-instruct L24 probe (transfer) | 5019 | -1.774 [-1.958, -1.609] | 0.409 [0.339, 0.490] | 1.596 [1.245, 2.024] | 1.376 [1.276, 1.488] |
| qwen7b-instruct | tag | own probe, fixed L20 | 2806 | 1.177 [0.981, 1.389] | -0.308 [-0.387, -0.226] | 0.548 [0.111, 1.163] | 0.511 [0.408, 0.612] |
| qwen7b-instruct | info | own probe, fixed L20 | 2806 | 1.160 [0.963, 1.370] | -0.319 [-0.401, -0.234] | 0.723 [0.278, 1.335] | 0.311 [0.196, 0.426] |

#### 2. Table A2 under strict, E001 and token-F1 (k = n_hops; % or F1 × 100; paired per question; mean ± SE over questions)

| model | metric | hops | n q | OWN | GOLDQ | GOLDDOC | GOLDDOC − GOLDQ | GOLDQ − OWN | 100 − GOLDDOC |
|---|---|---|---|---|---|---|---|---|---|
| qwen3b-instruct | strict | 2 | 100 | 21.6 ± 2.9 | 45.2 ± 3.9 | 56.2 ± 4.1 | 11.0 ± 2.9 | 23.6 ± 3.5 | 43.8 ± 4.1 |
| qwen3b-instruct | strict | 3 | 100 | 5.8 ± 1.4 | 24.4 ± 3.3 | 32.0 ± 3.6 | 7.6 ± 2.4 | 18.6 ± 3.3 | 68.0 ± 3.6 |
| qwen3b-instruct | strict | 4 | 100 | 7.4 ± 1.6 | 22.2 ± 3.3 | 34.8 ± 3.6 | 12.6 ± 2.5 | 14.8 ± 2.9 | 65.2 ± 3.6 |
| qwen3b-instruct | strict | all | 300 | 11.6 ± 1.3 | 30.6 ± 2.1 | 41.0 ± 2.3 | 10.4 ± 1.5 | 19.0 ± 1.9 | 59.0 ± 2.3 |
| qwen3b-instruct | E001 | 2 | 100 | 24.0 ± 2.9 | 52.0 ± 3.8 | 61.6 ± 3.9 | 9.6 ± 3.0 | 28.0 ± 3.4 | 38.4 ± 3.9 |
| qwen3b-instruct | E001 | 3 | 100 | 8.6 ± 2.0 | 32.2 ± 3.7 | 41.4 ± 3.9 | 9.2 ± 2.7 | 23.6 ± 3.6 | 58.6 ± 3.9 |
| qwen3b-instruct | E001 | 4 | 100 | 9.4 ± 1.9 | 24.8 ± 3.4 | 37.2 ± 3.7 | 12.4 ± 2.5 | 15.4 ± 3.1 | 62.8 ± 3.7 |
| qwen3b-instruct | E001 | all | 300 | 14.0 ± 1.4 | 36.3 ± 2.2 | 46.7 ± 2.3 | 10.4 ± 1.6 | 22.3 ± 2.0 | 53.3 ± 2.3 |
| qwen3b-instruct | token-F1 | 2 | 100 | 24.9 ± 2.9 | 50.1 ± 3.5 | 60.0 ± 3.7 | 10.0 ± 2.8 | 25.2 ± 3.1 | 40.0 ± 3.7 |
| qwen3b-instruct | token-F1 | 3 | 100 | 10.5 ± 1.7 | 33.5 ± 3.2 | 41.4 ± 3.3 | 7.9 ± 2.4 | 23.0 ± 3.1 | 58.6 ± 3.3 |
| qwen3b-instruct | token-F1 | 4 | 100 | 12.4 ± 1.9 | 33.9 ± 3.2 | 43.4 ± 3.5 | 9.4 ± 2.3 | 21.5 ± 2.8 | 56.6 ± 3.5 |
| qwen3b-instruct | token-F1 | all | 300 | 15.9 ± 1.3 | 39.2 ± 2.0 | 48.3 ± 2.1 | 9.1 ± 1.4 | 23.2 ± 1.7 | 51.7 ± 2.1 |
| E006-S-s0 | strict | 2 | 100 | 36.6 ± 3.9 | 56.4 ± 4.2 | 63.4 ± 4.1 | 7.0 ± 2.9 | 19.8 ± 3.4 | 36.6 ± 4.1 |
| E006-S-s0 | strict | 3 | 100 | 12.6 ± 2.3 | 35.0 ± 4.0 | 38.0 ± 4.0 | 3.0 ± 2.4 | 22.4 ± 3.4 | 62.0 ± 4.0 |
| E006-S-s0 | strict | 4 | 100 | 11.6 ± 2.3 | 29.4 ± 3.7 | 43.2 ± 3.9 | 13.8 ± 2.8 | 17.8 ± 2.7 | 56.8 ± 3.9 |
| E006-S-s0 | strict | all | 300 | 20.3 ± 1.8 | 40.3 ± 2.4 | 48.2 ± 2.4 | 7.9 ± 1.6 | 20.0 ± 1.8 | 51.8 ± 2.4 |
| E006-S-s0 | E001 | 2 | 100 | 40.4 ± 3.9 | 60.8 ± 4.1 | 67.2 ± 3.9 | 6.4 ± 2.9 | 20.4 ± 3.4 | 32.8 ± 3.9 |
| E006-S-s0 | E001 | 3 | 100 | 15.0 ± 2.5 | 38.4 ± 4.0 | 44.6 ± 4.0 | 6.2 ± 2.5 | 23.4 ± 3.5 | 55.4 ± 4.0 |
| E006-S-s0 | E001 | 4 | 100 | 12.4 ± 2.4 | 31.0 ± 3.8 | 44.6 ± 4.0 | 13.6 ± 2.9 | 18.6 ± 2.7 | 55.4 ± 4.0 |
| E006-S-s0 | E001 | all | 300 | 22.6 ± 1.9 | 43.4 ± 2.4 | 52.1 ± 2.3 | 8.7 ± 1.6 | 20.8 ± 1.9 | 47.9 ± 2.3 |
| E006-S-s0 | token-F1 | 2 | 100 | 44.2 ± 3.6 | 60.8 ± 3.7 | 66.3 ± 3.7 | 5.4 ± 2.4 | 16.6 ± 3.2 | 33.7 ± 3.7 |
| E006-S-s0 | token-F1 | 3 | 100 | 20.9 ± 2.3 | 45.5 ± 3.7 | 51.8 ± 3.4 | 6.4 ± 2.6 | 24.5 ± 3.2 | 48.2 ± 3.4 |
| E006-S-s0 | token-F1 | 4 | 100 | 20.1 ± 2.4 | 41.4 ± 3.3 | 54.7 ± 3.4 | 13.2 ± 2.7 | 21.3 ± 2.7 | 45.3 ± 3.4 |
| E006-S-s0 | token-F1 | all | 300 | 28.4 ± 1.7 | 49.2 ± 2.1 | 57.6 ± 2.0 | 8.3 ± 1.5 | 20.8 ± 1.8 | 42.4 ± 2.0 |
| qwen7b-instruct | strict | 2 | 100 | 41.0 ± 4.0 | 58.6 ± 4.3 | 65.4 ± 4.0 | 6.8 ± 3.4 | 17.6 ± 3.7 | 34.6 ± 4.0 |
| qwen7b-instruct | strict | 3 | 100 | 18.8 ± 3.1 | 30.6 ± 4.0 | 38.4 ± 4.1 | 7.8 ± 3.0 | 11.8 ± 3.8 | 61.6 ± 4.1 |
| qwen7b-instruct | strict | 4 | 100 | 16.0 ± 2.9 | 29.4 ± 3.7 | 41.4 ± 4.2 | 12.0 ± 2.8 | 13.4 ± 3.0 | 58.6 ± 4.2 |
| qwen7b-instruct | strict | all | 300 | 25.3 ± 2.0 | 39.5 ± 2.4 | 48.4 ± 2.5 | 8.9 ± 1.8 | 14.3 ± 2.0 | 51.6 ± 2.5 |
| qwen7b-instruct | E001 | 2 | 100 | 45.2 ± 4.1 | 63.2 ± 4.1 | 70.8 ± 3.8 | 7.6 ± 3.5 | 18.0 ± 3.6 | 29.2 ± 3.8 |
| qwen7b-instruct | E001 | 3 | 100 | 21.8 ± 3.2 | 36.8 ± 4.1 | 45.6 ± 4.1 | 8.8 ± 3.2 | 15.0 ± 4.1 | 54.4 ± 4.1 |
| qwen7b-instruct | E001 | 4 | 100 | 16.8 ± 2.9 | 32.2 ± 3.9 | 42.6 ± 4.1 | 10.4 ± 2.7 | 15.4 ± 3.0 | 57.4 ± 4.1 |
| qwen7b-instruct | E001 | all | 300 | 27.9 ± 2.1 | 44.1 ± 2.5 | 53.0 ± 2.4 | 8.9 ± 1.8 | 16.1 ± 2.1 | 47.0 ± 2.4 |
| qwen7b-instruct | token-F1 | 2 | 100 | 47.5 ± 3.7 | 63.6 ± 3.8 | 69.7 ± 3.3 | 6.1 ± 2.9 | 16.1 ± 3.3 | 30.3 ± 3.3 |
| qwen7b-instruct | token-F1 | 3 | 100 | 30.2 ± 3.1 | 43.2 ± 3.6 | 52.7 ± 3.6 | 9.6 ± 3.1 | 13.0 ± 3.3 | 47.3 ± 3.6 |
| qwen7b-instruct | token-F1 | 4 | 100 | 25.1 ± 2.9 | 40.6 ± 3.6 | 53.3 ± 3.9 | 12.6 ± 2.3 | 15.5 ± 2.9 | 46.7 ± 3.9 |
| qwen7b-instruct | token-F1 | all | 300 | 34.3 ± 2.0 | 49.1 ± 2.2 | 58.6 ± 2.1 | 9.4 ± 1.6 | 14.9 ± 1.8 | 41.4 ± 2.1 |

Summary (facts):
- Overall S4 fixed-layer AUROC at the tag vs at position (a):
  - qwen3b-instruct: 0.880 vs 0.860
  - E006-S-s0: 0.843 vs 0.830
  - qwen7b-instruct: 0.802 vs 0.817
- The transferred qwen3b-instruct probe on E006-S-s0 scored 0.826 at the tag and 0.825 at position (a).
- B2 S4 coefficient per SD for E006-S-s0:
  - at the tag: 4.491 [4.193, 4.838] with its own probe, 3.522 [3.297, 3.808] with the transferred probe
  - at position (a): 1.394 [1.269, 1.536] with its own probe, 1.376 [1.276, 1.488] with the transferred probe
- The d coefficient stayed positive for E006-S-s0 (0.192 to 0.414) and negative for both instruct models (−0.295 to −0.319) in every variant.
- The sufficient coefficient for E006-S-s0 was 0.411 [0.015, 0.847] at the tag with its own probe, and 1.080 to 1.676 in the other three variants.
- The 100 − GOLDDOC term at k = n_hops, pooled over 300 questions, under strict / E001 / token-F1:
  - qwen3b-instruct: 59.0 / 53.3 / 51.7
  - E006-S-s0: 51.8 / 47.9 / 42.4
  - qwen7b-instruct: 51.6 / 47.0 / 41.4

  SE is 2.0–2.5.
- The pooled GOLDQ − OWN and GOLDDOC − GOLDQ gaps changed by at most 4.2 points across the three metrics.
