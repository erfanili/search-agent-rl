#!/usr/bin/env python
"""E008 pilot summary, rev 2: per cell parse rate (closed <answer>), truncation rate (finish == "length" at the
4,096-token cap), mean searches, P(>= 2 searches), max searches, strict / E001 accuracy, search-count distribution;
5 resolved sub-question examples; closed-corpus retrievability (alias / support rule) on the pilot questions and on
all 900; 2 full episodes per model (sample 0: first pilot question with >= 2 searches under P2, and under P2-MH).
Stop checks: rev 2 item 6, strict accuracy below 0.10 for all three models (a model counts as below if every one of
its cells is below 0.10); card pilot rules parse < 0.95 and truncation > 0.02 reported per cell.
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from agent.paths import DATA  # noqa: E402

P = os.path.join(DATA, "logs", "E008", "pilot")
MODELS, CONDS = ["qwen3b-instruct", "E006-S-s0", "qwen7b-instruct"], ["P2", "P2-MH"]
ids = open(f"{P}/ids.txt").read().split()
rows = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(DATA, "data", "e008_mh.jsonl"))}
ret = [json.loads(l) for l in open(os.path.join(DATA, "logs", "E008", "retrievability", "hops.jsonl"))]
L, flags = ["# E008 pilot, rev 2 (50 fully retrievable MuSiQue questions, 17 / 17 / 16 of 2 / 3 / 4 hops; closed corpus; 5 episodes each)", ""], []
L += ["| model | prompt | episodes | parse rate | truncation rate | mean searches | P(≥2 searches) | max searches | strict acc | E001-rule acc | wall s |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
data, acc = {}, {}
for m in MODELS:
    for c in CONDS:
        f = f"{P}/rollouts/{m}/{c}/samples.jsonl"
        if not os.path.exists(f):
            L.append(f"| {m} | {c} | — (missing) | | | | | | | | |")
            flags.append(f"cell missing: {m} {c}")
            continue
        Q = [json.loads(l) for l in open(f)]
        data[(m, c)] = Q
        S = [s for q in Q for s in q["samples"]]
        pr, tr = np.mean([s["parse"] == "closed" for s in S]), np.mean([s["cap_hit"] for s in S])
        ns = [s["n_search"] for s in S]
        acc[(m, c)] = np.mean([s["strict"] for s in S])
        w = json.load(open(f"{P}/rollouts/{m}/{c}/run.json"))["wall_s"]
        L.append(f"| {m} | {c} | {len(S)} | {pr:.3f} | {tr:.3f} | {np.mean(ns):.2f} | {np.mean([n >= 2 for n in ns]):.3f} | {max(ns)} | "
                 f"{acc[(m, c)]:.3f} | {np.mean([s['correct'] for s in S]):.3f} | {w} |")
        if pr < 0.95:
            flags.append(f"(card pilot rule) parse {pr:.3f} < 0.95 ({m}, {c})")
        if tr > 0.02:
            flags.append(f"(card pilot rule) truncation {tr:.3f} > 0.02 ({m}, {c})")
below = [m for m in MODELS if all(acc.get((m, c), 0) < 0.10 for c in CONDS)]
if len(below) == len(MODELS):
    flags.append("STOP (rev 2 item 6): strict accuracy below 0.10 for all three models")
L += ["", f"Models with every cell below 0.10 strict accuracy: {below or 'none'}", "",
      "Search-count distribution (episodes with 0 / 1 / 2 / 3 / 4 / 5 / 6 searches):", ""]
for (m, c), Q in data.items():
    ns = [s["n_search"] for q in Q for s in q["samples"]]
    L.append(f"- {m} {c}: " + " / ".join(str(ns.count(k)) for k in range(7)))

L += ["", "## Resolved sub-questions (5 pilot questions with a templated or #k hop)", ""]
for x in [rows[i] for i in ids if any("#" in h["sub_question_orig"] or h["triple_form"] for h in rows[i]["hops"])][:5]:
    L.append(f"- **{x['question']}** → {x['answers'][0]} ({x['n_hops']} hops)")
    for h in x["hops"]:
        L.append(f"  - `{h['sub_question_orig']}` → {h['sub_question_resolved']} [{h['answer']}]")

L += ["", "## Retrievability, closed corpus (top-3; alias rule / support rule)", "",
      "| set | hop 1 | hop 2 | hop 3 | hop 4 | all hops (questions) |", "|---|---|---|---|---|---|"]
for name, sel in (("pilot (50 q)", set(ids)), ("all MuSiQue (900 q)", None)):
    X = [x for x in ret if sel is None or x["id"] in sel]
    cells = []
    for k in range(1, 5):
        v = [x for x in X if x["hop"] == k]
        cells.append(f"{np.mean([x['retrievable'] for x in v]):.3f} / {np.mean([x['support_retrieved'] for x in v]):.3f} ({len(v)})")
    qa, qs = {}, {}
    for x in X:
        qa[x["id"]] = qa.get(x["id"], True) and x["retrievable"]
        qs[x["id"]] = qs.get(x["id"], True) and x["support_retrieved"]
    L.append(f"| {name} | " + " | ".join(cells) + f" | {np.mean(list(qa.values())):.3f} / {np.mean(list(qs.values())):.3f} ({len(qa)}) |")

L += ["", "## Full episodes (sample 0)", ""]
for m in MODELS:
    for c in CONDS:
        if (m, c) not in data:
            continue
        Q = data[(m, c)]
        q = next((q for q in Q if q["samples"][0]["n_search"] >= 2), Q[0])
        s = q["samples"][0]
        L += [f"### {m}, {c}: {q['id']} ({q['n_hops']} hops)", f"Question: {q['question']}  Gold: {q['answers']}",
              f"n_search {s['n_search']}, finish {s['finish']}, answer {s['answer']!r}, strict {s['strict']}, E001 {s['correct']}",
              "```", s["text"], "```", ""]
L += ["## Stop checks", ""] + ([f"- {f}" for f in flags] if flags else ["- none"])
print("\n".join(L))
