# E008: Multi-hop audit: what do questions require, and how do agents misuse search?
Question: On multi-hop questions, how many hops does each model actually need (hops it doesn't know from memory), and does its search behavior (count, stopping, query content) track that need, or a fixed habit?
Parent: E007 (start of the multi-hop line)

## Part A: data and hop-level labels
- Data:
  - MuSiQue-Ans dev: 300 questions each of 2, 3 and 4 hops (seed 0; if a hop count has fewer than 300, take all of them). Keep question_decomposition, gold answers per hop, and supporting paragraphs.
  - 2WikiMultiHopQA dev: 100 per question type (compositional, inference, comparison, bridge_comparison), seed 0, with evidence triples and supporting facts.
  Save as data/e008_mh.jsonl (id, source, question, answers, n_hops, type, hops: [{sub_question_resolved, answer, aliases, support_title}]).
- Resolve MuSiQue sub-questions by substituting the gold answers of earlier hops for the "#k" placeholders. Show 5 examples in the pilot report.
- Retrievability check (no model): for every MuSiQue hop, query the retrieval server with the resolved gold sub-question (e5, wiki-18, top-3). retrievable = a gold answer alias appears in the passages. Flag questions with all hops retrievable. Report rates by hop position.
- Hop knowledge labels (MuSiQue only): for each resolved sub-question, use E001's rev-2 closed-book procedure (3-shot prompt, 5 samples, T=0.7, the same correctness rule). knowable = ≥3/5, unknown = 0/5, uncertain otherwise. Also run the full multi-hop question closed-book (5 samples).
  Label models: qwen3b-base, qwen3b-instruct, searchr1-3b, qwen7b-instruct. Trained checkpoints use qwen3b-instruct's labels.
- Per question: need = number of hops not knowable (count uncertain separately: need_strict counts unknown only, need_loose counts unknown + uncertain).
- Compositionality gap: share of questions where every hop is knowable but the full question is answered correctly in fewer than 3/5 samples.

## Part B: behavior audit
- Models (all with prefix caching off):
  1. Qwen2.5-3B (base)
  2. Qwen2.5-3B-Instruct
  3. searchr1-3b
  4. E006-S-s0 hf/step_100
  5. E006-O-s0 hf/step_100
  6. E007-N-s0 hf/step_100
  7. Qwen2.5-7B-Instruct
- Prompts:
  - P2 (the training context)
  - P6
  - P2-MH: I-NEU + two NEW demos (not from the eval sets), one answering directly and one making two dependent searches (the second query uses the first search's answer), in the same format and with similar <think> length as D-MIX. Save it in scripts/exp/E008_prompts.py.
  Reason: D-MIX demos never show more than 1 search, which could anchor the 1-search habit.
- Rollout: at most 6 searches, then a forced answer. 4,096 tokens per episode, 512 per turn, T=0.7, 5 episodes per question. Retrieval as before (top-3).
- Per episode, log: every query, the retrieved titles and text, the step index, n_search, the final answer, and correctness (strict rule and E001 rule).
- Coverage (MuSiQue): hop i is covered at step t if hop i's gold alias appears in any passage retrieved up to t. A hop is satisfied if it is covered OR knowable. proxy-sufficient at step t = all hops satisfied.
- Misuse taxonomy (per episode; report the rate per cell):
  - premature stop: answered while not proxy-sufficient
  - redundant search: a search made after proxy-sufficient; also a repeated query (normalized match to an earlier query) and a no-new-docs search (all top-3 titles seen before)
  - unnecessary search: need_strict = 0 and n_search ≥ 1 (question level); plus per step, a search covering no new hop
  - verbatim query: ≥80% of the query's words come from the question
  - bridge use: for searches at t ≥ 2, the query contains the gold answer of an earlier hop. Report this both overall and only when that hop was already covered.
  - plan without execution: <think> lays out multiple steps ("first", "then", "step 1", "after that"), but n_search ≤ 1. Report the rate plus 5 examples.

## Part C: counterfactual sufficiency (limited scope)
For qwen3b-instruct and E006-S-s0 under P2, on MuSiQue only: take the first episode per question. At every decision point (before each search, and before the answer), force an answer from the context so far (5 samples, T=0.7). sufficient = ≥3/5 correct. Report:
- P(sufficient) by step index
- P(stop | sufficient) and P(stop | insufficient)
- AUROC of the stop decision (actual) for sufficient vs insufficient, overall and within step index 1, 2 and 3
- the agreement between this label and proxy-sufficiency

## Pilot first
50 MuSiQue questions (mixed hop counts) × qwen3b-instruct and E006-S-s0 × P2 and P2-MH. Report: parse rate, truncation rate at 4,096, mean searches, 5 resolved sub-question examples, the retrievability rate, and 2 full episodes per model. Stop if parse is below 0.95, truncation above 0.02, or retrievability below 0.5 for any hop position. If it passes, run everything without waiting for me.

## Output wanted
1. Table A (labels, per label model): by hop count, knowable rate per hop position, need distribution (0/1/2/3/4), full-question closed-book accuracy, compositionality gap, and the retrievability rate.
2. Table B (behavior, per model × prompt × hop count; MuSiQue): mean searches, P(≥2 searches), Spearman(n_search, need_strict), Spearman(n_search, n_hops), and accuracy (strict). Report all questions, and only fully retrievable questions.
3. Table C (misuse taxonomy, per model × prompt): the rates defined above.
4. Table D: coverage curve, i.e. the share of questions proxy-sufficient after k searches, k = 0–6, per model under P2, with the share of episodes that stopped at each k overlaid.
5. Table E (Part C results).
6. Table F (2Wiki): Table B's columns by question type (n_hops from the evidence triples; need not available).
7. Files: $DATA_ROOT/logs/E008/... with per-episode logs, plus a tidy CSV.

## Revision 2 (Erfan, 2026-11-28)
Don't start the full run. Changes to E008 (record them in the card as rev 2):

1. Closed corpus for MuSiQue: build an e5 index over all paragraphs in MuSiQue-Ans dev (every question's 20 paragraphs, deduplicated by title + text), served as a second retrieval server on its own port. Use it for all MuSiQue rollouts and retrievability checks. Keep wiki-18 for 2Wiki and HotpotQA. Coverage can now also use gold support paragraphs directly: hop i is covered when its support paragraph is retrieved. Report both this and the alias rule.
2. Rerun retrievability for MuSiQue on the closed corpus. Stop if any hop position is below 0.8.
3. Templated hops: rewrite "X >> relation" sub-questions with a relation→question template map (one hand-written template per relation, covering at least 95% of templated hops; leave the rest as they are and flag them). Show 20 rewritten examples. Use the rewritten forms for the closed-book labels, and keep the originals in the data file.
4. Easier multi-hop on wiki-18: add 300 HotpotQA dev questions (distractor-setting dev, seed 0) next to the 400 2Wiki. Run the retrievability check for both (gold supporting-fact titles in the top 3 for an oracle query made from the question plus the bridge entity; or, simpler, report whether each supporting title is reachable by a title-only query). Report the rates; no stop rule for these.
5. Accuracy floor: make qwen7b-instruct a main analysis model next to qwen3b-instruct, including Part C (run Part C for qwen3b-instruct, E006-S-s0 and qwen7b-instruct).
6. Rerun the pilot: 50 MuSiQue questions on the closed corpus × qwen3b-instruct, E006-S-s0 and qwen7b-instruct × P2 and P2-MH. Report the same columns plus the retrievability table, and stop if accuracy is below 0.10 for all three models.
If it passes, run the full queue without waiting for me.

## Execution   ← you fill
### Setup (2026-11-27)
- Code: repo main (320f7a0 + unstaged E007/E008 changes); GPUs 4–7; prefix caching off in every vLLM engine. New scripts (`scripts/exp/`): `E008_data.py`, `E008_retrievability.py`, `E008_prompts.py`, `E008_labels.py`, `E008_rollout.py`, `E008_cf.py`, `E008_pilot.sh`, `E008_pilot_summary.py`, `E008_run.sh`, `E008_tables.py`.
- Data: card path data/e008_mh.jsonl → `$DATA_ROOT/data/e008_mh.jsonl` (+ `e008_mh.report.md`). Source: FlashRAG dev splits in `$DATA_ROOT/hf_cache` (RUC-NLPIR/FlashRAG_datasets musique, 2wikimultihopqa; same files as `$DATA_ROOT/eval/{musique,2wiki}/full.jsonl`), which keep MuSiQue's question_decomposition (per-hop answer, support paragraph) and 2Wiki's type / supporting_facts / context. MuSiQue dev here = answerable split, 2,417 (1,252 / 760 / 405 with 2 / 3 / 4 hops) → 300 each (numpy default_rng(0)). 2Wiki dev 12,576 → 100 per type. Total 1,300 rows.
- Retrieval server as E002–E007 (e5, wiki-18 IVF4096,SQ8, nprobe 64, top-3, localhost:8000).

### Decisions and implementation choices
1. MuSiQue triple-form hops ("X >> relation", 1,000 of the 2,700 sampled hops, 0.370) → "What is the <relation> of X?" (Erfan, 2026-11-27: fixed template); original kept as `sub_question_orig`. "#k" replaced by hop k's gold answer.
2. 2Wiki n_hops = number of distinct supporting-fact titles (Erfan, 2026-11-27; FlashRAG has no evidence triples): 2 for compositional / inference / comparison (300), 4 for bridge_comparison (100). Hops = one entry per supporting title, no sub-question or hop answer.
3. Hop aliases: MuSiQue gives one answer string per intermediate hop → aliases = [answer]; the last hop also gets the question's golden_answers.
4. Alias match (retrievability, coverage): normalized substring (cover_match's normalization) of the alias in the passage title + text.
5. P2-MH demos (`E008_prompts.py`): direct "How many legs does a spider have?" → eight; two dependent searches "What is the capital of the country where Mount Kilimanjaro is located?" (search "country where Mount Kilimanjaro is located" → Tanzania; search "capital of Tanzania" → Dodoma), information blocks frozen from our retriever (2026-11-27). Screened against all `$DATA_ROOT/eval/*/*.jsonl`: "Kilimanjaro" once (2Wiki dev_3630, a film title), "Dodoma" 0, "spider" only in unrelated questions. Candidates dropped because the first search's passages already contained the second hop's answer (Statue of Liberty → Colmar) or the topic occurs in the eval sets (Carmen / Bizet, Utzon).
6. Rollout: RolloutConfig(max_turns=6, depth_policy "max:6", response_length 4,096, max_obs_tokens 500, invalid_action "retry"); per turn max_tokens min(512, 8192 − context); E002 request seeding. Invalid turns count toward the 6 + 1 turns, so an episode can end at the turn budget without an answer.
7. Pilot ids: 17 / 17 / 16 MuSiQue questions of 2 / 3 / 4 hops (default_rng(0) within the E008 set), `$DATA_ROOT/logs/E008/pilot/ids.txt`.

### Retrievability (all 900 MuSiQue questions; `$DATA_ROOT/logs/E008/retrievability/`)
| hops | hop 1 | hop 2 | hop 3 | hop 4 | all hops retrievable |
|---|---|---|---|---|---|
| 2 | 0.677 | 0.673 | — | — | 0.450 |
| 3 | 0.633 | 0.767 | 0.680 | — | 0.317 |
| 4 | 0.460 | 0.773 | 0.527 | 0.577 | 0.093 |

n = 300 hops per cell; all hops 0.641 (n = 2,700). By form: triple-form hops 0.582 (n = 1,000), natural-language hops 0.675 (n = 1,700). The hop's support title is among the top-3 titles for 0.457 of hops. Examples of non-retrievable 4-hop first hops: "What airport is Lion Air part of?" [Juanda International Airport], "Who did the Ming court think the representatives were sent by?" [the Karmapa], "Who was the edict addressed to?" [the Karmapa].

### Pilot (2026-11-27 23:38–23:47; `$DATA_ROOT/logs/E008/pilot/`, summary.md)
| model | prompt | episodes | parse rate | truncation rate | mean searches | P(≥2 searches) | max searches | strict acc | E001-rule acc | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3b-instruct | P2 | 250 | 0.972 | 0.000 | 0.44 | 0.080 | 4 | 0.012 | 0.012 | 131.1 |
| qwen3b-instruct | P2-MH | 250 | 0.984 | 0.000 | 1.33 | 0.372 | 6 | 0.032 | 0.036 | 211.1 |
| E006-S-s0 | P2 | 250 | 0.988 | 0.000 | 2.06 | 0.476 | 6 | 0.080 | 0.084 | 222.7 |
| E006-S-s0 | P2-MH | 250 | 1.000 | 0.000 | 2.62 | 0.764 | 6 | 0.088 | 0.104 | 320.5 |

Search-count distribution (episodes with 0 / 1 / 2 / 3 / 4 / 5 / 6 searches):

- qwen3b-instruct P2: 169 / 61 / 12 / 7 / 1 / 0 / 0
- qwen3b-instruct P2-MH: 92 / 65 / 50 / 25 / 5 / 6 / 7
- E006-S-s0 P2: 26 / 105 / 47 / 27 / 11 / 12 / 22
- E006-S-s0 P2-MH: 8 / 51 / 81 / 52 / 25 / 13 / 20

Resolved sub-question examples:
- **Where was Tyler MacDuff's child educated?** → Blair High School (2 hops)
  - `Tyler MacDuff >> child` → What is the child of Tyler MacDuff? [Dana MacDuff]
  - `#1 >> educated at` → What is the educated at of Dana MacDuff? [Blair High School]
- **Who is the child of the person who followed Tihomir of Serbia?** → Saint Sava (2 hops)
  - `Tihomir of Serbia >> followed by` → What is the followed by of Tihomir of Serbia? [Stefan Nemanja]
  - `#1 >> child` → What is the child of Stefan Nemanja? [Saint Sava]
- **What is the place of birth of the person who submitted the first version of the equal rights amendment to congress in 1923?** → Mount Laurel Township (2 hops)
  - `who submitted the first version of the equal rights amendment to congress in 1923` → who submitted the first version of the equal rights amendment to congress in 1923 [Alice Paul]
  - `#1 >> place of birth` → What is the place of birth of Alice Paul? [Mount Laurel Township]
- **Which is the body of water by the village which borders Long Ditton?** → River Thames (2 hops)
  - `Long Ditton >> shares border with` → What is the shares border with of Long Ditton? [Thames Ditton]
  - `Which is the body of water by #1 ?` → Which is the body of water by Thames Ditton ? [River Thames]
- **What label is responsible for the performer of One Night in America?** → Kicking Mule Records (2 hops)
  - `One Night in America >> performer` → What is the performer of One Night in America? [Charlie Musselwhite]
  - `What label was responsible for #1 ?` → What label was responsible for Charlie Musselwhite ? [Kicking Mule Records]

Retrievability (pilot questions vs all):
| set | hop 1 | hop 2 | hop 3 | hop 4 | all hops retrievable |
|---|---|---|---|---|---|
| pilot (50 q) | 0.520 (50) | 0.680 (50) | 0.515 (33) | 0.438 (16) | 0.200 (50) |
| all MuSiQue (900 q) | 0.590 (900) | 0.738 (900) | 0.603 (600) | 0.577 (300) | 0.287 (900) |

By hop count x position (all 900; pilot in brackets):

- 2-hop: hop 1 0.677 [0.588]; hop 2 0.673 [0.588]
- 3-hop: hop 1 0.633 [0.529]; hop 2 0.767 [0.647]; hop 3 0.680 [0.588]
- 4-hop: hop 1 0.460 [0.438]; hop 2 0.773 [0.812]; hop 3 0.527 [0.438]; hop 4 0.577 [0.438]

Stop checks: parse ≥ 0.972 in every cell (pass); truncation 0.000 in every cell (pass); retrievability below 0.5: pooled hop position 4 on the pilot questions 0.438 (n = 16), and the 4-hop × hop 1 cell 0.460 on all 900 (pilot 0.438); pilot hop-count × position cells below 0.5: 4-hop hop 1 0.438, hop 3 0.438, hop 4 0.438 (n = 16 each). **Pilot stopped by the card's retrievability rule; the full run was not started.**
### Rev 2 (2026-11-28)
- MuSiQue paragraphs: FlashRAG keeps only each hop's support paragraph, so the official `musique_ans_v1.0_dev.jsonl` was downloaded from the public HF mirror dgslibisey/MuSiQue (sha256 15fa6379…f3abf3b) to `$DATA_ROOT/raw/musique_ans_v1.0/`. Check against FlashRAG: 2,417 = 2,417 questions, row i = FlashRAG dev_i (same question text), all 2,417 gold answers match, decompositions identical for 2,413.
- Closed corpus: 48,315 paragraphs of the 2,417 questions → 21,100 unique (title, text) → `$DATA_ROOT/corpus_musique/` (parquet, map.jsonl). Encoded with `retrieval/encode_corpus.py` as wiki-18 (e5-base-v2, "passage: " prefix, title format searchr1, max length 256; GPU 4, 13 s), index `retrieval/build_index.py --factory Flat` (exact inner product) → `corpus_musique/index_flat`; served by `retrieval/retrieval_server.py --device cpu --threads 8 --port 8001` (started 2026-11-27 23:54, still running).
- Data rev 2 (`E008_data.py`; rev-1 file kept as `e008_mh.rev1.jsonl`): same 900 MuSiQue and 400 2Wiki rows (same draws, checked), + 300 HotpotQA distractor dev (FlashRAG hotpotqa dev, 7,405; 238 bridge / 62 comparison; n_hops 2 for all), total 1,600. Hops now carry `support_doc_id` (closed corpus) and, for the last hop, the official answer_aliases.
- Relation templates (`E008_relations.py`): 66 relations, one template each, cover 1,000 / 1,000 templated hops (100%); none flagged. 20 examples in `$DATA_ROOT/data/e008_mh.report.md`, e.g. `Caroline LeRoy >> spouse` → "Who is the spouse of Caroline LeRoy?", `Van Hook Township >> located in the administrative territorial entity` → "In which administrative territorial entity is Van Hook Township located?", `Snappy Tomato Pizza >> location of formation` → "Where was Snappy Tomato Pizza formed?". The rewritten form is `sub_question_resolved` (used for retrievability and labels); the original is `sub_question_orig`.
- Retrievability rev 2 (`E008_retrievability.py`; rev-1 outputs kept as `*.rev1.*`); 2Wiki / HotpotQA use the title-only variant:

###### MuSiQue, closed corpus (localhost:8001, top-3; resolved gold sub-question)

####### alias rule

| hops | hop 1 | hop 2 | hop 3 | hop 4 | all hops retrievable (questions) |
|---|---|---|---|---|---|
| 2 | 0.973 (300) | 0.883 (300) | — | — | 0.857 (300) |
| 3 | 0.973 (300) | 0.920 (300) | 0.880 (300) | — | 0.773 (300) |
| 4 | 0.900 (300) | 0.937 (300) | 0.657 (300) | 0.810 (300) | 0.463 (300) |
| pooled | 0.949 (900) | 0.913 (900) | 0.768 (600) | 0.810 (300) | 0.698 (900) |

####### support-paragraph rule

| hops | hop 1 | hop 2 | hop 3 | hop 4 | all hops retrievable (questions) |
|---|---|---|---|---|---|
| 2 | 0.937 (300) | 0.843 (300) | — | — | 0.783 (300) |
| 3 | 0.937 (300) | 0.827 (300) | 0.860 (300) | — | 0.657 (300) |
| 4 | 0.880 (300) | 0.873 (300) | 0.643 (300) | 0.807 (300) | 0.390 (300) |
| pooled | 0.918 (900) | 0.848 (900) | 0.752 (600) | 0.807 (300) | 0.610 (900) |

###### 2Wiki and HotpotQA, wiki-18 (localhost:8000, top-3): supporting-fact title as a title-only query

| source | type | n questions | n titles | title reachable (exact) | title reachable (normalized) | all titles reachable (normalized, questions) |
|---|---|---|---|---|---|---|
| 2wiki | bridge_comparison | 100 | 400 | 0.455 | 0.460 | 0.070 |
| 2wiki | comparison | 100 | 200 | 0.430 | 0.435 | 0.190 |
| 2wiki | compositional | 100 | 200 | 0.605 | 0.610 | 0.420 |
| 2wiki | inference | 100 | 200 | 0.750 | 0.750 | 0.560 |
| 2wiki | all | 400 | 1000 | 0.539 | 0.543 | 0.310 |
| hotpotqa | bridge | 238 | 476 | 0.742 | 0.744 | 0.546 |
| hotpotqa | comparison | 62 | 124 | 0.677 | 0.677 | 0.452 |
| hotpotqa | all | 300 | 600 | 0.728 | 0.730 | 0.527 |

- By hop form (closed corpus, alias rule): triple-form 0.833 (n = 1,000), natural 0.910 (n = 1,700). 4-hop hop 3: 103 non-retrievable hops come from 10 distinct sub-questions (4-hop questions share sub-chains), e.g. "What shares a border with Outagamie County?" (19 hops), "What shares a border with Columbia?" (15), "New coins were a proclamation of independence by the Somali Muslim Ajuran Empire from whom?" (14), "Where did Martin Luther preach a sermon on Marian devotion a month before his death?" (11).
- **Stop (rev 2 item 2):** hop position 3 pooled is 0.768 (alias rule) / 0.752 (support rule), below 0.8; the 4-hop × hop 3 cell is 0.657 / 0.643. The pilot rerun (item 6) and the full queue were not started.

### Rev 2 continuation (Erfan, 2026-11-28): stop rule waived
- Erfan: "Proceed with rev 2; don't change retrieval (keep top-3 for comparability with E001–E007)." The rev-2 item 2 stop (hop position 3 pooled: 0.768 alias rule / 0.752 support rule, below 0.8) is waived. Reason recorded as given: the shortfall is concentrated in 4-hop hop 3 (0.657 / 0.643), whose 103 non-retrievable hops come from 10 shared sub-questions (4-hop questions share sub-chains). Retrieval unchanged: top-3, e5, closed corpus for MuSiQue, wiki-18 for 2Wiki / HotpotQA.
- Per-question flags (`$DATA_ROOT/logs/E008/retrievability/flags.jsonl`): `fully_retrievable_alias`, `fully_retrievable_support` (MuSiQue: every hop by the alias / support rule on the closed corpus; 2Wiki / HotpotQA: every supporting title reachable by a title-only query, normalized, used for both flags). Counts: MuSiQue 628 (alias) / 549 (support) of 900 (2-hop 257 / 3-hop 232 / 4-hop 139 by alias); 2Wiki 124 / 400; HotpotQA 158 / 300.
- Primary MuSiQue analyses: fully_retrievable_alias questions; also reported: all questions and fully_retrievable_support. 2Wiki and HotpotQA: secondary, every table split by the all-titles-reachable flag.
- Wiring: `E008_rollout.py` sends MuSiQue searches to localhost:8001 and 2Wiki / HotpotQA to 8000 (one batching retriever per server, E002 batching logic) and logs retrieved doc ids; `E008_tables.py` computes coverage, proxy-sufficiency, misuse and Part C agreement under both the alias and the support-paragraph rule; qwen7b-instruct P2 runs with saved contexts and Part C (`E008_cf.py`) for qwen3b-instruct, E006-S-s0, qwen7b-instruct. Full queue: 7 models × 3 prompts on all 1,600 questions, 4 label models, 3 Part C jobs.
- Pilot rev 2: 50 MuSiQue questions with fully_retrievable_alias (17 / 17 / 16 of 2 / 3 / 4 hops, default_rng(0) among the flagged questions), closed corpus, × qwen3b-instruct, E006-S-s0, qwen7b-instruct × P2, P2-MH. Stop rule (item 6) applied as: stop if every cell of every one of the three models has strict accuracy < 0.10; the card's parse / truncation pilot rules are also checked. Rev-1 pilot outputs moved to `$DATA_ROOT/logs/E008/pilot_rev1/`.

### Pilot rev 2 (2026-11-28 00:04–00:12, GPUs 4–7; `$DATA_ROOT/logs/E008/pilot/`, summary.md with 2 full episodes per model)
| model | prompt | episodes | parse rate | truncation rate | mean searches | P(≥2 searches) | max searches | strict acc | E001-rule acc | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3b-instruct | P2 | 250 | 0.984 | 0.000 | 0.47 | 0.076 | 6 | 0.096 | 0.096 | 110.5 |
| qwen3b-instruct | P2-MH | 250 | 1.000 | 0.000 | 1.30 | 0.360 | 6 | 0.164 | 0.180 | 184.0 |
| E006-S-s0 | P2 | 250 | 1.000 | 0.000 | 1.88 | 0.476 | 6 | 0.144 | 0.160 | 174.4 |
| E006-S-s0 | P2-MH | 250 | 1.000 | 0.000 | 2.40 | 0.756 | 6 | 0.220 | 0.240 | 265.3 |
| qwen7b-instruct | P2 | 250 | 1.000 | 0.000 | 0.55 | 0.128 | 6 | 0.144 | 0.160 | 210.3 |
| qwen7b-instruct | P2-MH | 250 | 1.000 | 0.000 | 1.05 | 0.332 | 6 | 0.184 | 0.196 | 315.8 |

Models with every cell below 0.10 strict accuracy: none

Search-count distribution (episodes with 0 / 1 / 2 / 3 / 4 / 5 / 6 searches):

- qwen3b-instruct P2: 175 / 56 / 6 / 7 / 4 / 0 / 2
- qwen3b-instruct P2-MH: 90 / 70 / 48 / 25 / 8 / 1 / 8
- E006-S-s0 P2: 11 / 120 / 69 / 19 / 13 / 5 / 13
- E006-S-s0 P2-MH: 8 / 53 / 107 / 45 / 9 / 7 / 21
- qwen7b-instruct P2: 166 / 52 / 16 / 12 / 3 / 0 / 1
- qwen7b-instruct P2-MH: 145 / 22 / 33 / 33 / 11 / 4 / 2

Retrievability, closed corpus (alias rule / support rule):
| set | hop 1 | hop 2 | hop 3 | hop 4 | all hops (questions) |
|---|---|---|---|---|---|
| pilot (50 q) | 1.000 / 0.900 (50) | 1.000 / 0.940 (50) | 1.000 / 1.000 (33) | 1.000 / 1.000 (16) | 1.000 / 0.860 (50) |
| all MuSiQue (900 q) | 0.949 / 0.918 (900) | 0.913 / 0.848 (900) | 0.768 / 0.752 (600) | 0.810 / 0.807 (300) | 0.698 / 0.610 (900) |

Stop checks: strict accuracy ≥ 0.10 in at least one cell for each of the three models (pass); parse ≥ 0.984, truncation 0.000 in every cell (pass). Full queue started (`E008_run.sh`).

### Retrieval watchdog (Erfan, 2026-11-28)
- Erfan asked that "the retrieval watchdog from E007" cover both servers. E007 had no retrieval-server watchdog (its chain had a training-log stall watchdog and a one-time resume after a retrieval-timeout failure), so a new one was written: `E008_retrieval_watchdog.sh`. Every 30 s it sends one test query (POST /retrieve, top-3, 60 s timeout) to port 8000 (wiki-18) and port 8001 (closed corpus). On a failure it re-probes after 5 s; if that also fails, it kills the server and restarts it with its original command. It then polls /health (up to 15 min) and appends the restart to `$DATA_ROOT/logs/E008/retrieval_restarts.jsonl`; log at `watchdog.log`.
- `E008_run.sh`: a job is rerun once, from scratch (cells write outputs only at the end), if it failed with "retrieval failed" in its log or if a server restart was detected while it ran (even when it exited 0). Attempt-1 files are kept as `*.attempt1.*`. Jobs with an existing run.json are skipped. The script refuses to start without the watchdog and stops it at the end (STOP_WATCHDOG).
- First queue (started 00:12:24) stopped at 00:30:29 to add this; its 4 running cells (qwen7b-instruct P2 / P6 / P2-MH, qwen3b-instruct P2, none finished) were discarded → `$DATA_ROOT/logs/E008/discarded_20261128_0012/`.
- Watchdog test, 00:30:40: the 8001 server (pid 2471287) was killed by hand; detected 00:31:13 (connection refused), restarted 00:31:38 (pid 2586567), answering. This test entry is in retrieval_restarts.jsonl, before the queue start, so no job reruns. The 8000 restart path is the same code and was not exercised.
- Queue restarted 00:31:49 with the watchdog running (25 jobs).

Retrieval-server restarts during the run (from retrieval_restarts.jsonl; detected → restarted, port, reason, jobs rerun):
- 2026-11-28 00:31:13 → 00:31:38, port 8001, connection refused (watchdog test, before the queue; no job affected)

### Full run (2026-11-28 00:31:49 – 05:32:57, GPUs 4–7; `$DATA_ROOT/logs/E008/`)
- Commit 320f7a0, 20 dirty files (the unstaged E007/E008 scripts and cards; recorded per job in run.json).
- 28 jobs (21 rollout cells, 4 label jobs, 3 Part C jobs), all exit 0 on attempt 1; no reruns (no `*.attempt1.*` files). Queue end 05:31:38; `E008_tables.py` exit 0 at 05:32:45; watchdog stopped 05:32:57.
- Retrieval-server restarts during the run: none (retrieval_restarts.jsonl has only the 00:31 test entry).
- Checkpoints used, still present after the run (LOAD_OK.json checked): `$DATA_ROOT/logs/E006/E006-S-s0/hf/step_100`, `$DATA_ROOT/logs/E006/E006-O-s0/hf/step_100`, `$DATA_ROOT/logs/E007/E007-N-s0/hf/step_100`. Base models from the HF cache (E001_prompts.MODELS).
- The closed-corpus server (port 8001, pid 2586567) and wiki-18 (port 8000) are still running.
- Outputs (912 MB): `rollouts/<model>/<cond>/{samples.jsonl, run.json}`, `labels/<model>/`, `partC/<model>/points.jsonl`, `e008_tables.md` (all tables, all subsets and both coverage rules), `e008_episodes.csv` (tidy, one row per episode), `tables.log`.

Rollout cells (1,600 questions × 5 episodes = 8,000 episodes each):

| model | cond | wall s | GPU | parse rate | truncation rate | retrieval queries 8000 / 8001 |
|---|---|---|---|---|---|---|
| qwen3b-base | P2 | 1893.3 | 7 | 0.992 | 0.0008 | 3607 / 4647 |
| qwen3b-base | P6 | 454.3 | 4 | 0.997 | 0.0001 | 475 / 499 |
| qwen3b-base | P2-MH | 4753.3 | 4 | 0.979 | 0.0008 | 5111 / 7794 |
| qwen3b-instruct | P2 | 1624.1 | 7 | 0.987 | 0.0000 | 2436 / 2027 |
| qwen3b-instruct | P6 | 914.1 | 7 | 0.985 | 0.0000 | 1959 / 840 |
| qwen3b-instruct | P2-MH | 4154.0 | 6 | 0.993 | 0.0000 | 4466 / 5589 |
| searchr1-3b | P2 | 1452.8 | 7 | 1.000 | 0.0000 | 2856 / 3427 |
| searchr1-3b | P6 | 468.7 | 5 | 1.000 | 0.0000 | 1236 / 1310 |
| searchr1-3b | P2-MH | 2352.8 | 7 | 1.000 | 0.0001 | 2333 / 2602 |
| qwen7b-instruct | P2 | 2749.4 | 4 | 0.995 | 0.0000 | 2454 / 2252 |
| qwen7b-instruct | P6 | 1104.7 | 6 | 0.996 | 0.0000 | 1687 / 1136 |
| qwen7b-instruct | P2-MH | 5857.5 | 5 | 0.993 | 0.0000 | 3589 / 4072 |
| E006-S-s0 | P2 | 3063.5 | 6 | 0.994 | 0.0001 | 4122 / 7777 |
| E006-S-s0 | P6 | 1892.6 | 5 | 0.976 | 0.0000 | 3721 / 6929 |
| E006-S-s0 | P2-MH | 5367.2 | 4 | 0.998 | 0.0000 | 5415 / 10118 |
| E006-O-s0 | P2 | 3398.6 | 5 | 0.999 | 0.0003 | 4492 / 9799 |
| E006-O-s0 | P6 | 1308.6 | 7 | 0.998 | 0.0000 | 3922 / 5258 |
| E006-O-s0 | P2-MH | 6813.4 | 6 | 0.998 | 0.0001 | 6977 / 13326 |
| E007-N-s0 | P2 | 2283.2 | 7 | 1.000 | 0.0000 | 4033 / 6548 |
| E007-N-s0 | P6 | 878.7 | 5 | 0.993 | 0.0000 | 2784 / 2758 |
| E007-N-s0 | P2-MH | 5563.5 | 7 | 1.000 | 0.0000 | 6340 / 11022 |

Label jobs (wall s): qwen3b-base 154.7, qwen3b-instruct 360.2, searchr1-3b 146.9, qwen7b-instruct 762.4. Part C (wall s, decision points on all 900): qwen3b-instruct 1,260.4 (1,282), qwen7b-instruct 2,401.8 (1,363), E006-S-s0 3,033.3 (2,400).

## Result      ← you fill (facts only)

All numbers are copied from `$DATA_ROOT/logs/E008/e008_tables.md` (full tables: every hop count, all three MuSiQue subsets, both coverage rules, Tables D, F, G in full). Primary subset: MuSiQue fully retrievable (alias rule), 628 questions (257 / 232 / 139 of 2 / 3 / 4 hops). Accuracy ± SE over questions; 5 episodes per question.

### Table A (hop labels per label model; MuSiQue, all 900)

| label model | hops | n | knowable rate hop 1 / 2 / 3 / 4 | need_strict 0/1/2/3/4 | need_loose 0/1/2/3/4 | full-question closed-book acc % | all hops knowable | comp. gap (of all-knowable) | comp. gap (of all) | fully retrievable alias / support |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3b-instruct | 2 | 300 | 0.110 / 0.160 / — / — | 20/97/183/0/0 | 7/67/226/0/0 | 6.8 ± 1.2 | 7 | 0.286 (2) | 0.007 | 0.857 / 0.783 |
| qwen3b-instruct | 3 | 300 | 0.213 / 0.353 / 0.140 / — | 6/80/144/70/0 | 2/38/130/130/0 | 4.1 ± 0.8 | 2 | 1.000 (2) | 0.007 | 0.773 / 0.657 |
| qwen3b-instruct | 4 | 300 | 0.140 / 0.290 / 0.150 / 0.187 | 1/27/76/136/60 | 0/12/27/140/121 | 1.4 ± 0.4 | 0 | — (0) | 0.000 | 0.463 / 0.390 |
| qwen7b-instruct | 2 | 300 | 0.240 / 0.233 / — / — | 44/123/133/0/0 | 20/102/178/0/0 | 9.7 ± 1.5 | 20 | 0.350 (7) | 0.023 | 0.857 / 0.783 |
| qwen7b-instruct | 3 | 300 | 0.243 / 0.477 / 0.177 / — | 12/96/152/40/0 | 3/50/160/87/0 | 4.7 ± 0.9 | 3 | 0.333 (1) | 0.003 | 0.773 / 0.657 |
| qwen7b-instruct | 4 | 300 | 0.187 / 0.340 / 0.217 / 0.220 | 2/38/89/109/62 | 0/19/59/114/108 | 5.1 ± 0.9 | 0 | — (0) | 0.000 | 0.463 / 0.390 |
| qwen3b-base | 2 | 300 | 0.100 / 0.143 / — / — | 21/92/187/0/0 | 7/59/234/0/0 | 5.3 ± 1.1 | 7 | 0.143 (1) | 0.003 | 0.857 / 0.783 |
| qwen3b-base | 3 | 300 | 0.150 / 0.300 / 0.140 / — | 13/66/126/95/0 | 1/25/124/150/0 | 2.1 ± 0.5 | 1 | 1.000 (1) | 0.003 | 0.773 / 0.657 |
| qwen3b-base | 4 | 300 | 0.160 / 0.260 / 0.133 / 0.127 | 3/19/89/122/67 | 0/1/38/125/136 | 1.4 ± 0.5 | 0 | — (0) | 0.000 | 0.463 / 0.390 |
| searchr1-3b | 2 | 300 | 0.107 / 0.153 / — / — | 18/99/183/0/0 | 7/64/229/0/0 | 4.9 ± 1.0 | 7 | 0.286 (2) | 0.007 | 0.857 / 0.783 |
| searchr1-3b | 3 | 300 | 0.147 / 0.317 / 0.110 / — | 15/59/119/107/0 | 1/19/131/149/0 | 2.3 ± 0.6 | 1 | 1.000 (1) | 0.003 | 0.773 / 0.657 |
| searchr1-3b | 4 | 300 | 0.133 / 0.277 / 0.180 / 0.153 | 1/20/101/116/62 | 0/1/36/148/115 | 1.8 ± 0.5 | 0 | — (0) | 0.000 | 0.463 / 0.390 |

Retrievability by hop position (closed corpus, top-3; alias / support rule):

- 2-hop: hop 1 0.973 / 0.937; hop 2 0.883 / 0.843
- 3-hop: hop 1 0.973 / 0.937; hop 2 0.920 / 0.827; hop 3 0.880 / 0.860
- 4-hop: hop 1 0.900 / 0.880; hop 2 0.937 / 0.873; hop 3 0.657 / 0.643; hop 4 0.810 / 0.807


### Table B, all hop counts pooled (MuSiQue, primary subset, n = 628 questions)

| model | prompt | subset | hops | n q | mean searches | P(≥2 searches) | Spearman(n_search, need_strict) | Spearman(n_search, n_hops) | strict acc % |
|---|---|---|---|---|---|---|---|---|---|
| qwen3b-instruct | P2 | fully retrievable (alias) | all | 628 | 0.45 | 0.076 | 0.018 | -0.022 | 6.2 ± 0.6 |
| qwen3b-instruct | P6 | fully retrievable (alias) | all | 628 | 0.21 | 0.037 | 0.063 | -0.075 | 4.9 ± 0.6 |
| qwen3b-instruct | P2-MH | fully retrievable (alias) | all | 628 | 1.15 | 0.311 | 0.097 | 0.080 | 12.9 ± 1.0 |
| qwen7b-instruct | P2 | fully retrievable (alias) | all | 628 | 0.49 | 0.110 | 0.096 | 0.151 | 10.5 ± 1.0 |
| qwen7b-instruct | P6 | fully retrievable (alias) | all | 628 | 0.26 | 0.031 | 0.113 | 0.074 | 6.7 ± 0.8 |
| qwen7b-instruct | P2-MH | fully retrievable (alias) | all | 628 | 0.83 | 0.251 | 0.042 | 0.164 | 12.8 ± 1.1 |
| E006-S-s0 | P2 | fully retrievable (alias) | all | 628 | 1.71 | 0.398 | 0.375 | 0.345 | 15.8 ± 1.1 |
| E006-S-s0 | P6 | fully retrievable (alias) | all | 628 | 1.56 | 0.385 | 0.274 | 0.230 | 13.5 ± 1.0 |
| E006-S-s0 | P2-MH | fully retrievable (alias) | all | 628 | 2.14 | 0.660 | 0.364 | 0.449 | 23.4 ± 1.3 |
| E006-O-s0 | P2 | fully retrievable (alias) | all | 628 | 2.06 | 0.475 | 0.334 | 0.378 | 20.2 ± 1.2 |
| E006-O-s0 | P6 | fully retrievable (alias) | all | 628 | 1.16 | 0.183 | 0.300 | 0.195 | 11.9 ± 1.0 |
| E006-O-s0 | P2-MH | fully retrievable (alias) | all | 628 | 2.77 | 0.825 | 0.318 | 0.496 | 28.7 ± 1.5 |
| E007-N-s0 | P2 | fully retrievable (alias) | all | 628 | 1.40 | 0.285 | 0.317 | 0.291 | 17.7 ± 1.2 |
| E007-N-s0 | P6 | fully retrievable (alias) | all | 628 | 0.64 | 0.033 | 0.106 | -0.134 | 10.3 ± 0.9 |
| E007-N-s0 | P2-MH | fully retrievable (alias) | all | 628 | 2.32 | 0.782 | 0.360 | 0.442 | 29.0 ± 1.4 |
| qwen3b-base | P2 | fully retrievable (alias) | all | 628 | 1.03 | 0.067 | 0.073 | 0.024 | 8.8 ± 0.8 |
| qwen3b-base | P6 | fully retrievable (alias) | all | 628 | 0.11 | 0.006 | 0.062 | 0.008 | 5.1 ± 0.6 |
| qwen3b-base | P2-MH | fully retrievable (alias) | all | 628 | 1.68 | 0.409 | 0.107 | 0.143 | 10.4 ± 0.8 |
| searchr1-3b | P2 | fully retrievable (alias) | all | 628 | 0.79 | 0.019 | 0.066 | -0.151 | 9.1 ± 0.8 |
| searchr1-3b | P6 | fully retrievable (alias) | all | 628 | 0.31 | 0.018 | 0.138 | 0.034 | 5.6 ± 0.7 |
| searchr1-3b | P2-MH | fully retrievable (alias) | all | 628 | 0.60 | 0.050 | 0.097 | 0.007 | 6.9 ± 0.7 |

### Table C (misuse taxonomy; MuSiQue primary subset; alias coverage rule; rate (count / denominator))

| model | prompt | premature stop (of answered) | redundant search (of searches) | unnecessary (need_strict = 0, ≥1 search) | search covering no new hop | verbatim query | bridge use (t ≥ 2) | bridge use, hop covered | plan without execution |
|---|---|---|---|---|---|---|---|---|---|
| qwen3b-instruct | P2 | 0.875 (2700/3085) | 0.053 (75/1427) | 0.345 (38/110) | 0.294 (419/1427) | 0.540 (771/1427) | 0.249 (102/409) | 0.282 (96/340) | 0.027 (86/3140) |
| qwen3b-instruct | P6 | 0.938 (2921/3114) | 0.082 (54/656) | 0.127 (14/110) | 0.279 (183/656) | 0.505 (331/656) | 0.220 (41/186) | 0.216 (37/171) | 0.021 (67/3140) |
| qwen3b-instruct | P2-MH | 0.719 (2241/3118) | 0.096 (346/3605) | 0.645 (71/110) | 0.327 (1179/3605) | 0.391 (1409/3605) | 0.377 (647/1714) | 0.392 (616/1571) | 0.040 (127/3140) |
| qwen7b-instruct | P2 | 0.854 (2678/3137) | 0.080 (124/1554) | 0.265 (69/260) | 0.325 (505/1554) | 0.380 (590/1554) | 0.324 (190/587) | 0.392 (179/457) | 0.022 (70/3140) |
| qwen7b-instruct | P6 | 0.915 (2868/3134) | 0.028 (23/824) | 0.069 (18/260) | 0.249 (205/824) | 0.513 (423/824) | 0.230 (35/152) | 0.284 (27/95) | 0.010 (31/3140) |
| qwen7b-instruct | P2-MH | 0.759 (2381/3139) | 0.141 (367/2609) | 0.327 (85/260) | 0.309 (805/2609) | 0.417 (1088/2609) | 0.442 (620/1404) | 0.465 (587/1262) | 0.010 (30/3140) |
| E006-S-s0 | P2 | 0.637 (1982/3110) | 0.087 (466/5379) | 0.618 (68/110) | 0.398 (2140/5379) | 0.593 (3191/5379) | 0.244 (616/2529) | 0.261 (573/2192) | 0.007 (22/3140) |
| E006-S-s0 | P6 | 0.690 (2092/3031) | 0.106 (518/4906) | 0.564 (62/110) | 0.417 (2044/4906) | 0.485 (2377/4906) | 0.243 (552/2268) | 0.262 (527/2012) | 0.005 (17/3140) |
| E006-S-s0 | P2-MH | 0.471 (1478/3137) | 0.115 (770/6720) | 0.809 (89/110) | 0.355 (2388/6720) | 0.406 (2730/6720) | 0.379 (1401/3692) | 0.401 (1345/3355) | 0.025 (78/3140) |
| E006-O-s0 | P2 | 0.539 (1691/3137) | 0.141 (912/6475) | 0.727 (80/110) | 0.427 (2768/6475) | 0.444 (2876/6475) | 0.304 (1055/3468) | 0.322 (1015/3154) | 0.034 (106/3140) |
| E006-O-s0 | P6 | 0.727 (2279/3134) | 0.075 (272/3640) | 0.491 (54/110) | 0.277 (1010/3640) | 0.509 (1851/3640) | 0.302 (347/1149) | 0.301 (322/1068) | 0.030 (95/3140) |
| E006-O-s0 | P2-MH | 0.363 (1141/3139) | 0.172 (1494/8698) | 0.909 (100/110) | 0.418 (3639/8698) | 0.381 (3316/8698) | 0.403 (2251/5587) | 0.416 (2204/5293) | 0.010 (30/3140) |
| E007-N-s0 | P2 | 0.624 (1959/3140) | 0.061 (270/4395) | 0.955 (105/110) | 0.253 (1114/4395) | 0.485 (2132/4395) | 0.454 (595/1311) | 0.473 (549/1160) | 0.113 (355/3140) |
| E007-N-s0 | P6 | 0.831 (2595/3121) | 0.022 (45/2023) | 0.382 (42/110) | 0.171 (346/2023) | 0.393 (795/2023) | 0.359 (60/167) | 0.368 (53/144) | 0.073 (230/3140) |
| E007-N-s0 | P2-MH | 0.393 (1235/3139) | 0.138 (1003/7283) | 0.982 (108/110) | 0.351 (2554/7283) | 0.343 (2495/7283) | 0.471 (1956/4157) | 0.489 (1875/3837) | 0.034 (108/3140) |
| qwen3b-base | P2 | 0.756 (2368/3132) | 0.041 (132/3220) | 0.865 (147/170) | 0.212 (682/3220) | 0.723 (2327/3220) | 0.146 (59/403) | 0.170 (58/342) | 0.003 (10/3140) |
| qwen3b-base | P6 | 0.966 (3027/3133) | 0.017 (6/352) | 0.059 (10/170) | 0.267 (94/352) | 0.608 (214/352) | 0.133 (6/45) | 0.162 (6/37) | 0.002 (7/3140) |
| qwen3b-base | P2-MH | 0.721 (2234/3100) | 0.129 (681/5270) | 0.694 (118/170) | 0.467 (2463/5270) | 0.521 (2744/5270) | 0.235 (651/2768) | 0.256 (640/2501) | 0.015 (48/3140) |
| searchr1-3b | P2 | 0.811 (2545/3140) | 0.015 (36/2477) | 0.677 (105/155) | 0.136 (337/2477) | 0.864 (2140/2477) | 0.138 (9/65) | 0.159 (7/44) | 0.011 (36/3140) |
| searchr1-3b | P6 | 0.945 (2967/3140) | 0.021 (20/975) | 0.232 (36/155) | 0.166 (162/975) | 0.827 (806/975) | 0.016 (1/61) | 0.018 (1/55) | 0.003 (9/3140) |
| searchr1-3b | P2-MH | 0.882 (2769/3139) | 0.017 (32/1887) | 0.406 (63/155) | 0.229 (433/1887) | 0.754 (1423/1887) | 0.132 (25/189) | 0.355 (22/62) | 0.011 (33/3140) |

Plan without execution, 5 examples (primary subset; first <think> block, up to 400 characters; one per cell, first 5 cells with examples):

- qwen3b-instruct P2, musique_dev_107 sample 2 (n_search 1): “To answer this question, I need to find information about the top PC manufacturer in 1994 and the company that merged with it in 2002. First, I will search for the top PC manufacturer in 1994 and then find out about the merger in 2002.”
- qwen3b-instruct P6, musique_dev_74 sample 2 (n_search 0): “To find the answer, I need to identify who submitted the first version of the equal rights amendment to Congress in 1923, and then find their place of birth. Alice Paul is known for her work on this amendment. She was born in Mount Laurel Township, New Jersey.”
- qwen3b-instruct P2-MH, musique_dev_75 sample 2 (n_search 1): “To answer this question, I need to find information about the Directory of Public Worship and its approval by parliament. Then, I should identify the parliament's modern equivalent and the year it began being based in that location.

First, I will search for the Directory of Public Worship and its approval.”
- qwen7b-instruct P2, musique_dev_1219 sample 2 (n_search 0): “The question involves multiple parts. First, I need to identify the country whose business news is covered by Corporate Corridor. Then, I need to determine which religion was the majority when that country was created. Finally, I need to find the Arabic word for that religion and its dictionary meaning. Corporate Corridor covers business news of India. India's main religion before its independence”
- qwen7b-instruct P6, musique_dev_1460 sample 1 (n_search 0): “To answer this, I need to identify the maker of the Acura Legend and the biggest automobile company in the world, and then find when these companies opened US assembly plants. The Acura Legend is made by Honda, and according to recent data, Tesla is the biggest automobile company in the world by market capitalization. However, Tesla did not exist when the Acura Legend was produced (starting in 198”


### Table E (Part C; P2; MuSiQue; first episode per question)

#### qwen3b-instruct, fully retrievable (alias) (893 decision points, 628 questions)

| d | n points | P(sufficient) | P(stop) | P(stop ∣ sufficient) | P(stop ∣ insufficient) | AUROC stop, sufficient vs insufficient [CI] | agreement with proxy, alias / support | kappa alias / support | alias: suff&proxy / suff&not / insuff&proxy / insuff&not |
|---|---|---|---|---|---|---|---|---|---|
| all | 893 | 0.040 | 0.691 | 0.833 (36) | 0.685 (857) | 0.574 [0.507, 0.633] | 0.903 / 0.931 | 0.284 / 0.291 | 21 / 15 / 72 / 785 |
| 1 | 628 | 0.021 | 0.691 | 0.615 (13) | 0.693 (615) | 0.461 [0.308, 0.585] | 0.979 / 0.979 | 0.371 / 0.371 | 4 / 9 / 4 / 611 |
| 2 | 194 | 0.093 | 0.768 | 0.944 (18) | 0.750 (176) | 0.597 [0.524, 0.648] | 0.732 / 0.814 | 0.222 / 0.212 | 13 / 5 / 47 / 129 |
| 3 | 45 | 0.111 | 0.511 | 1.000 (5) | 0.450 (40) | 0.775 [0.700, 0.850] | 0.756 / 0.800 | 0.308 / 0.296 | 4 / 1 / 10 / 30 |
| ≥4 | 26 | 0.000 | 0.423 | — | 0.423 (26) | — | 0.577 / 0.846 | 0.000 / 0.000 | 0 / 0 / 11 / 15 |

#### qwen3b-instruct, all (1282 decision points, 900 questions)

| d | n points | P(sufficient) | P(stop) | P(stop ∣ sufficient) | P(stop ∣ insufficient) | AUROC stop, sufficient vs insufficient [CI] | agreement with proxy, alias / support | kappa alias / support | alias: suff&proxy / suff&not / insuff&proxy / insuff&not |
|---|---|---|---|---|---|---|---|---|---|
| all | 1282 | 0.029 | 0.689 | 0.838 (37) | 0.684 (1245) | 0.577 [0.508, 0.634] | 0.926 / 0.948 | 0.276 / 0.284 | 21 / 16 / 79 / 1166 |
| 1 | 900 | 0.014 | 0.690 | 0.615 (13) | 0.691 (887) | 0.462 [0.312, 0.583] | 0.984 / 0.984 | 0.356 / 0.356 | 4 / 9 / 5 / 882 |
| 2 | 279 | 0.068 | 0.767 | 0.947 (19) | 0.754 (260) | 0.597 [0.529, 0.644] | 0.796 / 0.857 | 0.233 / 0.215 | 13 / 6 / 51 / 209 |
| 3 | 65 | 0.077 | 0.508 | 1.000 (5) | 0.467 (60) | 0.767 [0.700, 0.833] | 0.800 / 0.862 | 0.299 / 0.331 | 4 / 1 / 12 / 48 |
| ≥4 | 38 | 0.000 | 0.395 | — | 0.395 (38) | — | 0.711 / 0.895 | 0.000 / 0.000 | 0 / 0 / 11 / 27 |

#### E006-S-s0, fully retrievable (alias) (1665 decision points, 628 questions)

| d | n points | P(sufficient) | P(stop) | P(stop ∣ sufficient) | P(stop ∣ insufficient) | AUROC stop, sufficient vs insufficient [CI] | agreement with proxy, alias / support | kappa alias / support | alias: suff&proxy / suff&not / insuff&proxy / insuff&not |
|---|---|---|---|---|---|---|---|---|---|
| all | 1665 | 0.058 | 0.375 | 0.897 (97) | 0.342 (1568) | 0.777 [0.743, 0.805] | 0.832 / 0.881 | 0.251 / 0.240 | 65 / 32 / 247 / 1321 |
| 1 | 628 | 0.016 | 0.102 | 0.800 (10) | 0.091 (618) | 0.855 [0.707, 0.960] | 0.984 / 0.984 | 0.436 / 0.436 | 4 / 6 / 4 / 614 |
| 2 | 564 | 0.101 | 0.583 | 0.912 (57) | 0.546 (507) | 0.683 [0.640, 0.723] | 0.785 / 0.840 | 0.276 / 0.270 | 37 / 20 / 101 / 406 |
| 3 | 235 | 0.102 | 0.549 | 0.958 (24) | 0.502 (211) | 0.728 [0.674, 0.775] | 0.689 / 0.766 | 0.203 / 0.169 | 18 / 6 / 67 / 144 |
| ≥4 | 238 | 0.025 | 0.429 | 0.667 (6) | 0.422 (232) | 0.622 [0.436, 0.793] | 0.685 / 0.819 | 0.095 / 0.043 | 6 / 0 / 75 / 157 |

#### E006-S-s0, all (2400 decision points, 900 questions)

| d | n points | P(sufficient) | P(stop) | P(stop ∣ sufficient) | P(stop ∣ insufficient) | AUROC stop, sufficient vs insufficient [CI] | agreement with proxy, alias / support | kappa alias / support | alias: suff&proxy / suff&not / insuff&proxy / insuff&not |
|---|---|---|---|---|---|---|---|---|---|
| all | 2400 | 0.050 | 0.373 | 0.883 (120) | 0.346 (2280) | 0.769 [0.736, 0.797] | 0.859 / 0.903 | 0.254 / 0.221 | 76 / 44 / 294 / 1986 |
| 1 | 900 | 0.014 | 0.103 | 0.846 (13) | 0.092 (887) | 0.877 [0.763, 0.958] | 0.987 / 0.987 | 0.448 / 0.448 | 5 / 8 / 4 / 883 |
| 2 | 807 | 0.082 | 0.569 | 0.909 (66) | 0.538 (741) | 0.685 [0.639, 0.720] | 0.829 / 0.870 | 0.298 / 0.252 | 42 / 24 / 114 / 627 |
| 3 | 348 | 0.092 | 0.543 | 0.875 (32) | 0.509 (316) | 0.683 [0.614, 0.742] | 0.727 / 0.813 | 0.181 / 0.155 | 20 / 12 / 83 / 233 |
| ≥4 | 345 | 0.026 | 0.446 | 0.778 (9) | 0.438 (336) | 0.670 [0.530, 0.796] | 0.730 / 0.852 | 0.120 / 0.030 | 9 / 0 / 93 / 243 |

#### qwen7b-instruct, fully retrievable (alias) (932 decision points, 628 questions)

| d | n points | P(sufficient) | P(stop) | P(stop ∣ sufficient) | P(stop ∣ insufficient) | AUROC stop, sufficient vs insufficient [CI] | agreement with proxy, alias / support | kappa alias / support | alias: suff&proxy / suff&not / insuff&proxy / insuff&not |
|---|---|---|---|---|---|---|---|---|---|
| all | 932 | 0.085 | 0.674 | 0.823 (79) | 0.660 (853) | 0.581 [0.535, 0.623] | 0.892 / 0.901 | 0.413 / 0.356 | 45 / 34 / 67 / 786 |
| 1 | 628 | 0.054 | 0.697 | 0.676 (34) | 0.699 (594) | 0.489 [0.413, 0.564] | 0.949 / 0.949 | 0.383 / 0.383 | 11 / 23 / 9 / 585 |
| 2 | 190 | 0.142 | 0.647 | 0.926 (27) | 0.601 (163) | 0.662 [0.601, 0.718] | 0.774 / 0.795 | 0.345 / 0.261 | 19 / 8 / 35 / 128 |
| 3 | 67 | 0.224 | 0.552 | 0.933 (15) | 0.442 (52) | 0.746 [0.640, 0.827] | 0.791 / 0.791 | 0.514 / 0.399 | 13 / 2 / 12 / 40 |
| ≥4 | 47 | 0.064 | 0.638 | 1.000 (3) | 0.614 (44) | 0.693 [0.625, 0.761] | 0.745 / 0.851 | 0.163 / 0.150 | 2 / 1 / 11 / 33 |

#### qwen7b-instruct, all (1363 decision points, 900 questions)

| d | n points | P(sufficient) | P(stop) | P(stop ∣ sufficient) | P(stop ∣ insufficient) | AUROC stop, sufficient vs insufficient [CI] | agreement with proxy, alias / support | kappa alias / support | alias: suff&proxy / suff&not / insuff&proxy / insuff&not |
|---|---|---|---|---|---|---|---|---|---|
| all | 1363 | 0.067 | 0.660 | 0.837 (92) | 0.647 (1271) | 0.595 [0.556, 0.633] | 0.908 / 0.919 | 0.378 / 0.329 | 47 / 45 / 81 / 1190 |
| 1 | 900 | 0.049 | 0.703 | 0.727 (44) | 0.702 (856) | 0.513 [0.440, 0.580] | 0.950 / 0.950 | 0.305 / 0.305 | 11 / 33 / 12 / 844 |
| 2 | 267 | 0.105 | 0.596 | 0.929 (28) | 0.556 (239) | 0.686 [0.623, 0.741] | 0.828 / 0.854 | 0.377 / 0.319 | 20 / 8 / 38 / 201 |
| 3 | 108 | 0.148 | 0.491 | 0.938 (16) | 0.413 (92) | 0.762 [0.679, 0.832] | 0.833 / 0.861 | 0.496 / 0.435 | 13 / 3 / 15 / 77 |
| ≥4 | 88 | 0.045 | 0.614 | 1.000 (4) | 0.595 (84) | 0.702 [0.649, 0.756] | 0.807 / 0.864 | 0.201 / 0.083 | 3 / 1 / 16 / 68 |


### Facts
- MuSiQue primary subset, strict accuracy: highest E007-N-s0 P2-MH 29.0 ± 1.4 and E006-O-s0 P2-MH 28.7 ± 1.5; lowest qwen3b-instruct P6 4.9 ± 0.6. Under P2: qwen3b-instruct 6.2 ± 0.6, qwen7b-instruct 10.5 ± 1.0, E006-S-s0 15.8 ± 1.1, E006-O-s0 20.2 ± 1.2, E007-N-s0 17.7 ± 1.2.
- P2-MH vs P2, mean searches (primary subset): higher for 6 of 7 models (searchr1-3b 0.79 → 0.60 is the exception); P(≥2 searches) under P2-MH ranges 0.050 (searchr1-3b) to 0.825 (E006-O-s0).
- Spearman(n_search, need_strict), primary subset: 0.018–0.138 for the four untrained models under P2 and P6; 0.317–0.375 for E006-S-s0 / E006-O-s0 / E007-N-s0 under P2 and P2-MH; under P6 0.274 / 0.300 / 0.106.
- Table A: questions with all hops knowable (qwen3b-instruct labels) 7 / 2 / 0 of 300 at 2 / 3 / 4 hops; full-question closed-book accuracy 1.4–9.7% across label models and hop counts.
- Part C (primary subset), AUROC of stop for sufficient vs insufficient, all d: qwen3b-instruct 0.574 [0.507, 0.633] (36 sufficient of 893 points), qwen7b-instruct 0.581 [0.535, 0.623] (79 of 932), E006-S-s0 0.777 [0.743, 0.805] (97 of 1,665). P(sufficient) at d = 1: 0.021 / 0.054 / 0.016.
- All 21 cells: parse rate ≥ 0.976, truncation ≤ 0.0008.
- 2Wiki (Table F) and HotpotQA (Table G) are in e008_tables.md, split by type and the all-titles-reachable flag.

