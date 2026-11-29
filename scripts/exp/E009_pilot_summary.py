#!/usr/bin/env python
"""E009 pilot summary (card): parse rate per Part A condition, GOLDQ coverage per hop position (alias and support rules;
cells with k = n_hops, a hop counts as covered if any passage retrieved in the episode covers it), accuracy per cell,
2 full GOLDQ and 2 full GOLDDOC episodes (sample 0 of the first two questions' k = n_hops cells), Part B counts and
hidden-state shapes. Stop checks: GOLDQ coverage below 0.85 at any hop position (alias rule), parse below 0.95 in any
Part A condition (also reported for the Part B rollouts and forced answers).
  .venv-verl/bin/python scripts/exp/E009_pilot_summary.py > $DATA_ROOT/logs/E009/pilot/summary.md
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E009_common import E, rows_by_id  # noqa: E402
from E008_tables import contains  # noqa: E402

P = os.path.join(E, "pilot")
M = "qwen3b-instruct"
R = rows_by_id()
A = [json.loads(l) for l in open(f"{P}/partA/{M}/samples.jsonl")]
L, flags = [f"# E009 pilot (20 MuSiQue primary questions, 7 / 7 / 6 of 2 / 3 / 4 hops; {M}; P2; closed corpus)", ""], []


def cov(row, s, i, rule):
    h = row["hops"][i]
    for x in s["searches"]:
        if rule == "alias" and any(contains(h["aliases"], a + " " + b) for a, b in zip(x["titles"], x["texts"])):
            return True
        if rule == "support" and str(h["support_doc_id"]) in x["doc_ids"]:
            return True
    return False


L += ["## Part A: parse rate and accuracy per condition (all k pooled)", "",
      "| cond | cells | episodes | parse rate | strict acc | E001 acc | n_search = k |", "|---|---|---|---|---|---|---|"]
for c in ("CB", "OWN", "GOLDQ", "GOLDDOC"):
    X = [x for x in A if x["cond"] == c]
    S = [s for x in X for s in x["samples"]]
    pr = np.mean([s["parse"] == "closed" for s in S])
    L.append(f"| {c} | {len(X)} | {len(S)} | {pr:.3f} | {np.mean([s['strict'] for s in S]):.3f} | {np.mean([s['correct'] for s in S]):.3f} | "
             f"{np.mean([s['n_search'] == x['k'] for x in X for s in x['samples']]):.3f} |")
    if pr < 0.95:
        flags.append(f"STOP: parse {pr:.3f} < 0.95 ({c})")

L += ["", "## Part A: strict accuracy by hop count and k", "", "| hops | cond | " + " | ".join(f"k={k}" for k in range(5)) + " |",
      "|---|---|" + "---|" * 5]
for h in (2, 3, 4):
    for c in ("OWN", "GOLDQ", "GOLDDOC"):
        cells = []
        for k in range(5):
            X = [x for x in A if x["n_hops"] == h and (x["cond"] == c or (k == 0 and x["cond"] == "CB")) and x["k"] == k]
            cells.append(f"{np.mean([s['strict'] for x in X for s in x['samples']]):.2f} ({len(X)})" if X else "—")
        L.append(f"| {h} | {c} | " + " | ".join(cells) + " |")

L += ["", "## GOLDQ / GOLDDOC / OWN coverage per hop position (cells with k = n_hops; alias / support rule)", "",
      "| cond | hop 1 | hop 2 | hop 3 | hop 4 |", "|---|---|---|---|---|"]
for c in ("GOLDQ", "GOLDDOC", "OWN"):
    cells = []
    for i in range(4):
        v = [(cov(R[x["id"]], s, i, "alias"), cov(R[x["id"]], s, i, "support")) for x in A
             if x["cond"] == c and x["k"] == x["n_hops"] and x["n_hops"] > i for s in x["samples"]]
        al, su = np.mean([a for a, _ in v]), np.mean([b for _, b in v])
        cells.append(f"{al:.3f} / {su:.3f} ({len(v)})")
        if c == "GOLDQ" and al < 0.85:
            flags.append(f"STOP: GOLDQ coverage {al:.3f} < 0.85 at hop {i + 1} (alias rule)")
    L.append(f"| {c} | " + " | ".join(cells) + " |")

L += ["", "## Example episodes (sample 0, k = n_hops)", ""]
for c in ("GOLDQ", "GOLDDOC"):
    X = [x for x in A if x["cond"] == c and x["k"] == x["n_hops"]]
    for x in [X[0], X[-1]]:
        r, s = R[x["id"]], x["samples"][0]
        L += [f"### {c}-{x['k']}: {x['id']} ({x['n_hops']} hops)", f"Question: {r['question']}  Gold: {r['answers']}",
              "Own queries (replaced): " + " | ".join(repr(q["own_query"]) for q in s["searches"]),
              f"n_search {s['n_search']}, finish {s['finish']}, answer {s['answer']!r}, strict {s['strict']}, E001 {s['correct']}",
              "```", s["text"], "```", ""]

B = os.path.join(P, "partB", M)
ro = [json.loads(l) for l in open(f"{B}/rollouts.jsonl")]
S = [s for q in ro for s in q["samples"]]
pts = [json.loads(l) for l in open(f"{B}/points.jsonl")]
hr = json.load(open(f"{B}/hidden_run.json"))
pr_b = np.mean([s["parse"] == "closed" for s in S])
pr_f = np.mean([y["parse"] == "closed" for x in pts for y in x["samples"]])
L += ["## Part B (3 episodes per question)", "",
      f"- rollouts: {len(S)} episodes, parse {pr_b:.3f}, mean searches {np.mean([s['n_search'] for s in S]):.2f}, strict acc {np.mean([s['strict'] for s in S]):.3f}",
      f"- decision points: {len(pts)} (forced {sum(x['forced'] for x in pts)}; '<' merged into the previous token {sum(x['lt_merged'] for x in pts)}); "
      f"by d: " + ", ".join(f"d={d}: {sum(x['d'] == d for x in pts)}" for d in sorted({x['d'] for x in pts})),
      f"- stop rate {np.mean([x['stop'] for x in pts]):.3f}; sufficient {sum(x['sufficient'] for x in pts)} of {len(pts)}; forced-answer parse {pr_f:.3f}",
      f"- n_covered distribution: " + ", ".join(f"{k}: {sum(x['n_covered'] == k for x in pts)}" for k in range(5)),
      f"- hidden states: H shape {hr['H_shape']} (points x layers x hidden), layers {hr['layers']}; context tokens {hr['context_tokens_min_max']}",
      f"- S5: {hr['s5_reasons']}", ""]
L += ["## Stop checks", ""] + ([f"- {f}" for f in flags] if flags else ["- none (GOLDQ coverage >= 0.85 at every hop position, parse >= 0.95)"])
print("\n".join(L))
