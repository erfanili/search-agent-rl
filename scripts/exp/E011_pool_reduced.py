#!/usr/bin/env python
"""E011 Part B reduced pools (Erfan 2026-11-28), built from the same sources as E011_pool_data.py.

  .venv-verl/bin/python scripts/exp/E011_pool_reduced.py

musique   all 3-hop (4,387) and 4-hop (1,175) train questions + 5,000 of the 14,376 2-hop, numpy
          default_rng(0).choice(14376, 5000, replace=False) over the 2-hop rows in file order = 10,562.
hotpotqa  5,000 of the 90,447 distractor-train questions, default_rng(0).choice(90447, 5000, replace=False).
2wiki     5,000 of FlashRAG's 15,000-row train subset, keeping its 2/4-hop mix:* stratified by n_hops (distinct
          supporting-fact titles), per stratum round(5000 * share), drawn with default_rng(0) per stratum (2-hop first).
Rows kept in dataset order; same row format as e011_pool.jsonl (E011_pool_data.titled).
Output: $DATA_ROOT/data/e011_pool_reduced.jsonl + e011_pool_reduced.report.json
"""
import glob, json, os, sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E011_pool_data import HF, OUT, titled  # noqa: E402

RED = OUT.replace("e011_pool.jsonl", "e011_pool_reduced.jsonl")


def main():
    from datasets import Dataset, concatenate_datasets
    full = [json.loads(l) for l in open(OUT)]
    mus = [r for r in full if r["source"] == "musique"]
    two = [i for i, r in enumerate(mus) if r["n_hops"] == 2]
    pick = set(np.array(two)[np.random.default_rng(0).choice(len(two), 5000, replace=False)].tolist())
    rows = [r for i, r in enumerate(mus) if r["n_hops"] > 2 or i in pick]
    fs = sorted(glob.glob(f"{HF}/hotpotqa___hotpot_qa/distractor/0.0.0/*/hotpot_qa-train-*.arrow"))
    hp = concatenate_datasets([Dataset.from_file(f) for f in fs])
    sel = sorted(np.random.default_rng(0).choice(len(hp), 5000, replace=False).tolist())
    rows += titled([dict(hp[i], answers=[hp[i]["answer"]]) for i in sel], "hotpotqa", "")
    wk = Dataset.from_file(glob.glob(f"{HF}/RUC-NLPIR___flash_rag_datasets/2wikimultihopqa/0.0.0/*/flash_rag_datasets-train.arrow")[0])
    W = []
    for r in wk:
        m = r["metadata"]
        W.append({"id": r["id"], "question": r["question"], "answers": r["golden_answers"], "type": m["type"],
                  "supporting_facts": m["supporting_facts"], "context": m["context"]})
    nh = np.array([len(set(w["supporting_facts"]["title"])) for w in W])
    hops = sorted(set(nh.tolist()))
    quota = {h: int(round(5000 * (nh == h).mean())) for h in hops}
    quota[hops[0]] += 5000 - sum(quota.values())
    rng = np.random.default_rng(0)
    sel = sorted(sum((np.flatnonzero(nh == h)[rng.choice((nh == h).sum(), quota[h], replace=False)].tolist() for h in hops), []))
    rows += titled([W[i] for i in sel], "2wiki", " ")
    rep = {"n": len(rows), "by_source": dict(Counter(r["source"] for r in rows)),
           "n_hops": {s: dict(sorted(Counter(r["n_hops"] for r in rows if r["source"] == s).items())) for s in ("musique", "hotpotqa", "2wiki")},
           "2wiki_15k_hop_mix": {int(h): int((nh == h).sum()) for h in hops}, "2wiki_quota": {int(k): v for k, v in quota.items()}}
    with open(RED, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(rep, open(RED.replace(".jsonl", ".report.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
