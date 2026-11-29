#!/usr/bin/env python
"""E011 Part A: MuSiQue-Ans train closed corpus (deduplicated like the E008 dev corpus) and overlap with the dev corpus.

  .venv-verl/bin/python scripts/exp/E011_corpus.py

Input: $DATA_ROOT/raw/musique_ans_v1.0/musique_ans_v1.0_train.jsonl (HF mirror dgslibisey/MuSiQue, revision
c8f4f8c9 = the dev file's revision; 19,938 questions).
Every paragraph of every train question, deduplicated by (title, paragraph_text), doc id = first-occurrence order
(E008_data.py) -> $DATA_ROOT/corpus_musique_train/parquet/train-00000-of-00001.parquet (id, title, text) + map.jsonl
(raw id, paragraph idx, doc id). Overlap = train corpus paragraphs whose exact (title, text) is in the dev corpus
(corpus_musique/parquet); nothing is removed. Report -> corpus_musique_train/report.json
"""
import json, os, sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from agent.paths import DATA  # noqa: E402

RAW = os.path.join(DATA, "raw", "musique_ans_v1.0", "musique_ans_v1.0_train.jsonl")
CC = os.path.join(DATA, "corpus_musique_train")
DEV = os.path.join(DATA, "corpus_musique", "parquet", "train-00000-of-00001.parquet")


def main():
    raw = [json.loads(l) for l in open(RAW)]
    docs, key2id, pmap = [], {}, []
    for r in raw:
        for p in r["paragraphs"]:
            k = (p["title"], p["paragraph_text"])
            if k not in key2id:
                key2id[k] = len(docs)
                docs.append(k)
            pmap.append({"raw_id": r["id"], "idx": p["idx"], "doc_id": key2id[k]})
    os.makedirs(f"{CC}/parquet", exist_ok=True)
    pq.write_table(pa.table({"id": [str(i) for i in range(len(docs))], "title": [t for t, _ in docs], "text": [x for _, x in docs]}),
                   f"{CC}/parquet/train-00000-of-00001.parquet")
    with open(f"{CC}/map.jsonl", "w") as f:
        for x in pmap:
            f.write(json.dumps(x) + "\n")
    dv = pq.read_table(DEV).to_pydict()
    dev = set(zip(dv["title"], dv["text"]))
    ov = [k for k in docs if k in dev]
    sup = {(p["title"], p["paragraph_text"]) for r in raw for p in r["paragraphs"] if p.get("is_supporting")}
    rep = {"n_questions": len(raw), "answerable": sum(bool(r.get("answerable", True)) for r in raw),
           "n_paragraph_slots": len(pmap), "n_unique_title_text": len(docs), "n_dev_corpus": len(dev),
           "overlap_with_dev": len(ov), "overlap_share_of_train": round(len(ov) / len(docs), 4),
           "overlap_share_of_dev": round(len(ov) / len(dev), 4),
           "n_unique_supporting": len(sup), "supporting_overlap_with_dev": len(sup & dev),
           "unique_titles": len({t for t, _ in docs}), "dev_titles_in_train": len({t for t, _ in dev} & {t for t, _ in docs})}
    json.dump(rep, open(f"{CC}/report.json", "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
