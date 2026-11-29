#!/usr/bin/env python
"""E010 tables, pilot checks, examples and tidy CSV.

  .venv-verl/bin/python scripts/exp/E010_tables.py [--pilot] > $DATA_ROOT/logs/E010[/pilot]/e010_tables.md

Input: $DATA_ROOT/logs/E010[/pilot]/<model>/forks.jsonl (E010_forks.py).
Per question and branch, rates are means over the 5 continuations; table cells are means over questions ± SE.
P(answer) / P(search) = share of continuations whose next action is <answer> / <search> (no action -> neither;
counted in "no action"). Sensitivities are per-question paired differences, mean with a 95% CI from 1,000
bootstrap resamples of questions (seed 0).
  fork 1: P(answer | INJECT-ALL) - P(answer | INJECT-PART)
  fork 2: P(search | DROP) - P(search | REAL)
Accuracy (strict, E001, token-F1) counts continuations without a parsed answer as wrong (0); parse rate per branch
is reported; sensitivities are also reported on parsed continuations only (robustness; Erfan 2026-11-28).
Pilot checks: INJECT blocks equal the Search-R1 format of exactly the gold paragraphs (hop order; INJECT-PART
without the last hop), DROP blocks have 3 passages and none contains a gold alias of any hop, parse >= 0.95
(continuations, per model and branch).
"""
import argparse, csv, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E009_common import gold_docs, rows_by_id  # noqa: E402
from E010_forks import E10, covers, inject_docs  # noqa: E402
from agent.search_r1_rollout import passages_to_string  # noqa: E402

MODELS = ["qwen3b-instruct", "E006-S-s0", "E006-O-s0", "E007-N-s0", "qwen7b-instruct"]
BR = {1: ["REAL", "INJECT-ALL", "INJECT-PART"], 2: ["REAL", "DROP"]}


def ms(v):
    v = np.asarray(v, float)
    return (v.mean(), v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else (v.mean() if len(v) else np.nan, np.nan)


def pse(v, scale=1.0, nd=3):
    if not len(v):
        return "—"
    m, s = ms(v)
    return f"{scale * m:.{nd}f} ± {scale * s:.{nd}f}"


def boot(v):
    v = np.asarray(v, float)
    if not len(v):
        return "—"
    rng = np.random.default_rng(0)
    b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
    return f"{v.mean():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}] (n {len(v)})"


def rate(S, key, val=None):
    return np.mean([(s[key] == val) if val is not None else s[key] for s in S])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    base = os.path.join(E10, "pilot") if a.pilot else E10
    R, docs = rows_by_id(), gold_docs()
    F = {}
    for m in MODELS:
        f = os.path.join(base, m, "forks.jsonl")
        if os.path.exists(f):
            F[m] = [json.loads(l) for l in open(f)]
    out = [f"# E010 tables{' (pilot)' if a.pilot else ''}", "",
           "MuSiQue, E009 Part A questions" + (" (pilot: 20)" if a.pilot else " (300)") +
           "; P2; closed corpus top-3; 5 continuations per branch; means over questions ± SE. Definitions: header of scripts/exp/E010_tables.py.", ""]
    flags, CSV = [], []

    # ---- checks
    out += ["## Checks", "", "| model | questions | fork 1 found | fork 2 found | base episodes | INJECT exact | DROP: 3 passages, no gold alias | parse (min over branches) | no next action |",
            "|---|---|---|---|---|---|---|---|---|"]
    for m, Q in F.items():
        inj_ok = inj_n = drop_ok = drop_n = 0
        pr, nona = {}, 0
        for q in Q:
            r = R[q["id"]]
            for k in (1, 2):
                fk = q[f"fork{k}"]
                if not fk:
                    continue
                for b, x in fk["branches"].items():
                    S = x["samples"]
                    pr.setdefault((k, b), []).extend(s["parse"] == "closed" for s in S)
                    nona += sum(s["next_action"] is None for s in S)
                    if b.startswith("INJECT"):
                        D = inject_docs(r, docs, b == "INJECT-PART")
                        exp = f"\n\n<information>{passages_to_string(D).strip()}</information>\n\n"
                        hops = r["hops"][:-1] if b == "INJECT-PART" else r["hops"]
                        ok = x["block_text"] == exp and all(docs[str(h["support_doc_id"])]["contents"].partition("\n")[2] in x["block_text"] for h in hops)
                        if b == "INJECT-PART":
                            last = docs[str(r["hops"][-1]["support_doc_id"])]["contents"].partition("\n")[2]
                            shared = any(str(h["support_doc_id"]) == str(r["hops"][-1]["support_doc_id"]) for h in hops)
                            ok = ok and (shared or last not in x["block_text"])
                        inj_ok += ok
                        inj_n += 1
                    if b == "DROP":
                        ok = x["n_kept"] == 3 and not any(covers(r, *docs[i]["contents"].partition("\n")[::2]) for i in x["doc_ids"])
                        drop_ok += ok
                        drop_n += 1
        pmin = min(np.mean(v) for v in pr.values()) if pr else float("nan")
        n1 = sum(q["fork1"] is not None for q in Q)
        n2 = sum(q["fork2"] is not None for q in Q)
        out.append(f"| {m} | {len(Q)} | {n1} | {n2} | {sum(len(q['tries']) for q in Q)} | {inj_ok} / {inj_n} | {drop_ok} / {drop_n} | {pmin:.3f} | {nona} |")
        if inj_ok < inj_n:
            flags.append(f"STOP: {m}: {inj_n - inj_ok} INJECT blocks are not exactly the gold paragraphs")
        if drop_ok < drop_n:
            flags.append(f"STOP: {m}: {drop_n - drop_ok} DROP blocks fail (fewer than 3 passages or a gold alias)")
        if pmin < 0.95:
            flags.append(f"STOP: {m}: parse {pmin:.3f} < 0.95 in " + ", ".join(f"fork {k} {b} {np.mean(v):.3f}" for (k, b), v in pr.items() if np.mean(v) < 0.95))
        out.append("")
        out.append(f"Parse by branch ({m}): " + ", ".join(f"fork {k} {b} {np.mean(v):.3f}" for (k, b), v in sorted(pr.items())))
        out.append("")

    # ---- per-question rates
    def per_q(Q, k, hop=None):
        P = {}
        for q in Q:
            fk = q[f"fork{k}"]
            if not fk or (hop is not None and q["n_hops"] != hop):
                continue
            P[q["id"]] = {b: fk["branches"][b]["samples"] for b in BR[k]}
        return P

    out += ["## Table A (fork 1, at the first search; per question means over 5 continuations)", "",
            "| model | n q (skipped) | branch | P(answer immediately) | mean further searches | strict acc | token-F1 | E001 acc | hops covered (share) | parse rate |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    sens1, sens1p = {}, {}
    pp = lambda S: [x for x in S if x['parse'] == 'closed']
    for m, Q in F.items():
        P = per_q(Q, 1)
        for b in BR[1]:
            out.append(f"| {m} | {len(P)} ({len(Q) - len(P)}) | {b} | " + " | ".join(
                pse([rate(v[b], key, val) for v in P.values()]) for key, val in (("next_action", "answer"), ("n_further", None), ("strict", None), ("f1", None), ("correct", None))) +
                f" | {pse([np.mean([s['n_covered'] / R[i]['n_hops'] for s in v[b]]) for i, v in P.items()])} | "
                f"{np.mean([s['parse'] == 'closed' for v in P.values() for s in v[b]]):.3f} ({sum(len(v[b]) for v in P.values())}) |")
        sens1[m] = {i: rate(v["INJECT-ALL"], "next_action", "answer") - rate(v["INJECT-PART"], "next_action", "answer") for i, v in P.items()}
        sens1p[m] = {i: rate(pp(v["INJECT-ALL"]), "next_action", "answer") - rate(pp(v["INJECT-PART"]), "next_action", "answer")
                     for i, v in P.items() if pp(v["INJECT-ALL"]) and pp(v["INJECT-PART"])}
    out += (["", "Fork 1 evidence sensitivity, P(answer | INJECT-ALL) − P(answer | INJECT-PART) [95% bootstrap CI over questions]:", "",
            "| model | sensitivity (all continuations) | parsed continuations only* |", "|---|---|---|"] +
            [f"| {m} | {boot(list(v.values()))} | {boot(list(sens1p[m].values()))} |" for m, v in sens1.items()] +
            ["", "*per question, rates over the continuations with a closed <answer> in each branch; questions with none in a branch are dropped.", ""])

    out += ["## Table B (fork 2, at the first search that covers a new hop)", "",
            "| model | n q (skipped) | branch | P(search again at next decision) | mean further searches | strict acc | token-F1 | E001 acc | hops covered (share) | parse rate |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    sens2, sens2p = {}, {}
    for m, Q in F.items():
        P = per_q(Q, 2)
        for b in BR[2]:
            out.append(f"| {m} | {len(P)} ({len(Q) - len(P)}) | {b} | " + " | ".join(
                pse([rate(v[b], key, val) for v in P.values()]) for key, val in (("next_action", "search"), ("n_further", None), ("strict", None), ("f1", None), ("correct", None))) +
                f" | {pse([np.mean([s['n_covered'] / R[i]['n_hops'] for s in v[b]]) for i, v in P.items()])} | "
                f"{np.mean([s['parse'] == 'closed' for v in P.values() for s in v[b]]):.3f} ({sum(len(v[b]) for v in P.values())}) |")
        sens2[m] = {i: rate(v["DROP"], "next_action", "search") - rate(v["REAL"], "next_action", "search") for i, v in P.items()}
        sens2p[m] = {i: rate(pp(v["DROP"]), "next_action", "search") - rate(pp(v["REAL"]), "next_action", "search")
                     for i, v in P.items() if pp(v["DROP"]) and pp(v["REAL"])}
    out += (["", "Fork 2 sensitivity, P(search | DROP) − P(search | REAL) [95% bootstrap CI over questions]:", "",
            "| model | sensitivity (all continuations) | parsed continuations only* |", "|---|---|---|"] +
            [f"| {m} | {boot(list(v.values()))} | {boot(list(sens2p[m].values()))} |" for m, v in sens2.items()] + [""])

    out += ["## Table C (sensitivities by hop count; [95% bootstrap CI] (n questions))", "",
            "| model | hops | fork 1: P(ans ∣ ALL) − P(ans ∣ PART) | fork 1, parsed only | fork 2: P(search ∣ DROP) − P(search ∣ REAL) | fork 2, parsed only |", "|---|---|---|---|---|---|"]
    for m in F:
        for h in (2, 3, 4):
            hb = lambda d: boot([v for i, v in d.items() if R[i]['n_hops'] == h])
            out.append(f"| {m} | {h} | {hb(sens1[m])} | {hb(sens1p[m])} | {hb(sens2[m])} | {hb(sens2p[m])} |")
    out.append("")

    # ---- CSV
    for m, Q in F.items():
        for q in Q:
            for k in (1, 2):
                fk = q[f"fork{k}"]
                if not fk:
                    continue
                for b, x in fk["branches"].items():
                    for s in x["samples"]:
                        CSV.append({"model": m, "id": q["id"], "n_hops": q["n_hops"], "fork": k, "branch": b, "base_t": fk["base_t"],
                                    "fork_search": fk["fork_search"], "j": s["j"], "next_action": s["next_action"] or "",
                                    "next_forced": int(s["next_forced"]), "n_further": s["n_further"], "finish": s["finish"],
                                    "parse": s["parse"], "strict": s["strict"], "correct": s["correct"], "f1": round(s["f1"], 4),
                                    "n_covered": s["n_covered"]})
    if CSV:
        with open(os.path.join(base, "e010_continuations.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(CSV[0]))
            w.writeheader()
            w.writerows(CSV)

    # ---- examples: per model, fork-1 question with the largest |sensitivity|, fork-2 likewise, and the first fork-1 question
    ex = ["# E010 example forks (sample 0 of each branch; full text)", ""]
    for m, Q in F.items():
        byid = {q["id"]: q for q in Q}
        pick = []
        if sens1[m]:
            pick.append((1, max(sens1[m], key=lambda i: abs(sens1[m][i]))))
        if sens2[m]:
            pick.append((2, max(sens2[m], key=lambda i: abs(sens2[m][i]))))
        rest = [i for i in sens1[m] if (1, i) not in pick]
        if rest:
            pick.append((1, rest[0]))
        for k, i in pick:
            q, fk = byid[i], byid[i][f"fork{k}"]
            ex += [f"## {m}, fork {k}: {i} ({q['n_hops']} hops)", f"Question: {q['question']}  Gold: {q['answers']}",
                   f"Base try {fk['base_t']}, fork at search {fk['fork_search']}, query {fk['query']!r}. Next actions per branch (5 continuations): " +
                   "; ".join(f"{b}: " + ",".join(str(s['next_action']) for s in x['samples']) for b, x in fk["branches"].items()), "",
                   "### Prefix (shared)", "```", fk["prefix_text"], "```"]
            for b, x in fk["branches"].items():
                s = x["samples"][0]
                ex += [f"### {b} (sample 0: next {s['next_action']}, further searches {s['n_further']}, answer {s['answer']!r}, strict {s['strict']}, F1 {s['f1']:.2f})",
                       "```", x["block_text"] + s["text"], "```"]
            ex.append("")
    open(os.path.join(base, "e010_examples.md"), "w").write("\n".join(ex))

    out += ["## Stop checks", ""] + ([f"- {f}" for f in flags] if flags else ["- none"])
    print("\n".join(out))


if __name__ == "__main__":
    main()
