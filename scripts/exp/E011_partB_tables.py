#!/usr/bin/env python
"""E011 Part B: merge shards into the per-question pool file and write the solvability table.

  .venv-verl/bin/python scripts/exp/E011_partB_tables.py --model qwen3b-instruct [--pilot]

Input: $DATA_ROOT/logs/E011[/pilot]/partB/<model>/shard_*.jsonl (E011_partB.py).
Per question: solvable = >= 1 of 3 GOLDDOC samples strict-correct; n_golddoc_correct (strict), n_golddoc_e001,
golddoc_f1 (mean of 3), n_free_correct (strict), n_free_e001, free_f1 (mean of 3), free_mean_searches, n_hops,
source, type.
Table per source x hop count: n; solvable rate; free success rate p = n_free_correct / 3 on solvable questions
(mean); expected share of GRPO groups (5 rollouts) with mixed rewards, mean over questions of 1 - p^5 - (1 - p)^5,
on solvable questions and on all questions; parse rates (closed <answer>) of GOLDDOC and free samples. Mean ± SE.
Output: $DATA_ROOT/data/e011_train_pool_<model>.jsonl (card: data/e011_train_pool_<model>.jsonl; pilot: under
logs/E011/pilot/), and <partB dir>/partB_table.md
"""
import argparse, glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E011_partB import E11  # noqa: E402
from agent.paths import DATA  # noqa: E402


def pse(v, scale=100, nd=1):
    v = np.asarray(v, float)
    if not len(v):
        return "—"
    se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    return f"{scale * v.mean():.{nd}f} ± {scale * se:.{nd}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    d = os.path.join(E11, "pilot" if a.pilot else "", "partB", a.model)
    X = [json.loads(l) for f in sorted(glob.glob(f"{d}/shard_*.jsonl")) for l in open(f)]
    P = []
    for x in X:
        G, F = x["golddoc"], x["free"]
        P.append({"id": x["id"], "source": x["source"], "n_hops": x["n_hops"], "type": x["type"],
                  "solvable": int(sum(s["strict"] for s in G) >= 1), "n_golddoc_correct": sum(s["strict"] for s in G),
                  "n_golddoc_e001": sum(s["correct"] for s in G), "golddoc_f1": round(float(np.mean([s["f1"] for s in G])), 4),
                  "n_free_correct": sum(s["strict"] for s in F), "n_free_e001": sum(s["correct"] for s in F),
                  "free_f1": round(float(np.mean([s["f1"] for s in F])), 4),
                  "free_mean_searches": round(float(np.mean([s["n_search"] for s in F])), 3),
                  "golddoc_parse": sum(s["parse"] == "closed" for s in G), "free_parse": sum(s["parse"] == "closed" for s in F)})
    of = os.path.join(d, f"e011_train_pool_{a.model}.jsonl") if a.pilot else os.path.join(DATA, "data", f"e011_train_pool_{a.model}.jsonl")
    with open(of, "w") as f:
        for r in P:
            f.write(json.dumps(r) + "\n")
    L = [f"# E011 Part B: {a.model}{' (pilot)' if a.pilot else ''}", "",
         f"{len(P)} questions; GOLDDOC k = n_hops (P2, own queries) and free P2-MH, 3 samples each; strict rule; mean ± SE (%).", "",
         "| source | hops | n | solvable | free success on solvable | mixed-group share (solvable) | mixed-group share (all) | GOLDDOC parse | free parse | free mean searches |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    mixed = lambda q: 1 - q ** 5 - (1 - q) ** 5
    for s in ("musique", "hotpotqa", "2wiki", "all"):
        hops = sorted({r["n_hops"] for r in P if s in ("all", r["source"])}) + ["all"]
        for h in hops:
            S = [r for r in P if s in ("all", r["source"]) and h in ("all", r["n_hops"])]
            if not S:
                continue
            V = [r for r in S if r["solvable"]]
            L.append(f"| {s} | {h} | {len(S)} | {pse([r['solvable'] for r in S])} | {pse([r['n_free_correct'] / 3 for r in V])} | "
                     f"{pse([mixed(r['n_free_correct'] / 3) for r in V])} | {pse([mixed(r['n_free_correct'] / 3) for r in S])} | "
                     f"{pse([r['golddoc_parse'] / 3 for r in S])} | {pse([r['free_parse'] / 3 for r in S])} | "
                     f"{np.mean([r['free_mean_searches'] for r in S]):.2f} |")
    open(f"{d}/partB_table.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
