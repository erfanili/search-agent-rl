#!/usr/bin/env python
"""E011 Part B question pools (rows with gold paragraphs per hop).

  .venv-verl/bin/python scripts/exp/E011_pool_data.py

musique   all 19,938 MuSiQue-Ans train questions (raw musique_ans_v1.0_train.jsonl). Hops in question_decomposition
          order; hop i's gold paragraph = its support paragraph (doc id in corpus_musique_train). answers = answer +
          answer_aliases. n_hops = len(question_decomposition).
hotpotqa  10,000 of the 90,447 HotpotQA distractor train questions (HF hotpot_qa, distractor), numpy
          default_rng(0).choice(n, 10000, replace=False), kept in dataset order. answers = [answer].
2wiki     10,000 of FlashRAG's 15,000-row 2WikiMultiHopQA train subset (Erfan 2026-11-28), same draw.
          answers = golden_answers.
HotpotQA / 2Wiki: n_hops = number of distinct supporting-fact titles (E008 rule); hop i's gold paragraph = the
full context paragraph of the i-th distinct title in supporting_facts order (HotpotQA sentences joined with "",
2Wiki with " "), as a document {"id": "<source>:<title>", "contents": '"<title>"\\n<text>'}.
Output: $DATA_ROOT/data/e011_pool.jsonl (id, source, question, answers, n_hops, type, gold_docs [per hop]),
        e011_pool.report.json
"""
import glob, json, os, sys
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from agent.paths import DATA  # noqa: E402

HF = os.path.join(DATA, "hf_cache", "datasets")
RAW = os.path.join(DATA, "raw", "musique_ans_v1.0", "musique_ans_v1.0_train.jsonl")
TC = os.path.join(DATA, "corpus_musique_train", "parquet", "train-00000-of-00001.parquet")
OUT = os.path.join(DATA, "data", "e011_pool.jsonl")


def titled(rows, src, join):
    out = []
    for r in rows:
        sf, ctx = r["supporting_facts"], r["context"]
        titles = list(dict.fromkeys(sf["title"]))
        body = {t: join.join(s) for t, s in zip(ctx["title"], ctx["sentences"] if "sentences" in ctx else ctx["content"])}
        if not all(t in body for t in titles):
            continue
        out.append({"id": f"{src}:{r['id']}", "source": src, "question": r["question"], "answers": r["answers"],
                    "n_hops": len(titles), "type": r.get("type"),
                    "gold_docs": [{"id": f"{src}:{t}", "contents": f'"{t}"\n{body[t]}'} for t in titles]})
    return out


def main():
    from datasets import Dataset, concatenate_datasets
    rows = []
    c = pq.read_table(TC).to_pydict()
    key2id = {(t, x): i for i, t, x in zip(c["id"], c["title"], c["text"])}
    for r in map(json.loads, open(RAW)):
        P = {p["idx"]: p for p in r["paragraphs"]}
        G = []
        for h in r["question_decomposition"]:
            p = P[h["paragraph_support_idx"]]
            G.append({"id": key2id[(p["title"], p["paragraph_text"])], "contents": f'"{p["title"]}"\n{p["paragraph_text"]}'})
        rows.append({"id": f"musique:{r['id']}", "source": "musique", "question": r["question"],
                     "answers": [r["answer"]] + list(r.get("answer_aliases", [])), "n_hops": len(G), "type": r["id"].split("__")[0],
                     "gold_docs": G})
    rep = {"musique": len(rows)}
    fs = sorted(glob.glob(f"{HF}/hotpotqa___hotpot_qa/distractor/0.0.0/*/hotpot_qa-train-*.arrow"))
    hp = concatenate_datasets([Dataset.from_file(f) for f in fs])
    sel = sorted(np.random.default_rng(0).choice(len(hp), 10000, replace=False).tolist())
    H = [dict(hp[i], answers=[hp[i]["answer"]]) for i in sel]
    rows += titled(H, "hotpotqa", "")
    rep["hotpotqa_train_total"], rep["hotpotqa"] = len(hp), sum(r["source"] == "hotpotqa" for r in rows)
    wk = Dataset.from_file(glob.glob(f"{HF}/RUC-NLPIR___flash_rag_datasets/2wikimultihopqa/0.0.0/*/flash_rag_datasets-train.arrow")[0])
    sel = sorted(np.random.default_rng(0).choice(len(wk), 10000, replace=False).tolist())
    W = []
    for i in sel:
        r = wk[i]
        m = r["metadata"]
        W.append({"id": r["id"], "question": r["question"], "answers": r["golden_answers"], "type": m["type"],
                  "supporting_facts": m["supporting_facts"], "context": m["context"]})
    rows += titled(W, "2wiki", " ")
    rep["2wiki_train_total"], rep["2wiki"] = len(wk), sum(r["source"] == "2wiki" for r in rows)
    rep["n_hops"] = {s: dict(sorted(Counter(r["n_hops"] for r in rows if r["source"] == s).items())) for s in ("musique", "hotpotqa", "2wiki")}
    rep["types"] = {s: dict(Counter(r["type"] for r in rows if r["source"] == s)) for s in ("musique", "hotpotqa", "2wiki")}
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(rep, open(OUT.replace(".jsonl", ".report.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
