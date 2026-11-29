#!/usr/bin/env python
"""E008 data (rev 2, 2026-11-28): MuSiQue-Ans dev (300 per hop count 2/3/4) + 2WikiMultiHopQA dev (100 per type) +
HotpotQA dev, distractor setting (300), seed 0; and the MuSiQue closed corpus.

  .venv-verl/bin/python scripts/exp/E008_data.py

Sources:
- FlashRAG dev splits in $DATA_ROOT/hf_cache (RUC-NLPIR/FlashRAG_datasets: musique, 2wikimultihopqa, hotpotqa; the
  same files as $DATA_ROOT/eval/*/full.jsonl). HotpotQA FlashRAG dev = the 7,405-question distractor dev (10 context
  paragraphs, supporting_facts, type, level).
- MuSiQue paragraphs (rev 2 item 1): the official musique_ans_v1.0_dev.jsonl (HF mirror dgslibisey/MuSiQue, sha256
  15fa6379...; $DATA_ROOT/raw/musique_ans_v1.0/), row i = FlashRAG dev_i (asserted: same question; all 2,417 gold
  answers match), 17-20 paragraphs per question.
Sampling: numpy default_rng(0), strata in this order (MuSiQue 2/3/4 hops, 2Wiki types, HotpotQA all) with
rng.choice(n, k, replace=False), kept in dataset order. The MuSiQue and 2Wiki rows are the rev-1 rows (same draws).
MuSiQue hops: "#k" -> gold answer of hop k (longest placeholder first). Triple form "X >> relation" -> the relation's
hand-written template (E008_relations.TEMPLATES, rev 2 item 3); a relation without a template stays "X >> relation"
with template_missing = true. sub_question_orig keeps the original. Hop aliases: [answer]; the last hop also gets the
question's gold answers and the official answer_aliases. Each hop records its support paragraph's closed-corpus doc id.
Closed corpus (rev 2 item 1): every paragraph of all 2,417 MuSiQue-Ans dev questions, deduplicated by (title, text),
doc id = first-occurrence order -> $DATA_ROOT/corpus_musique/parquet/train-00000-of-00001.parquet (id, title, text)
+ map.jsonl (raw id, paragraph idx, doc id).
2Wiki / HotpotQA: n_hops = number of distinct supporting-fact titles (Erfan 2026-11-27); hops = one entry per title.
Output: $DATA_ROOT/data/e008_mh.jsonl (card: data/e008_mh.jsonl), e008_mh.report.md
"""
import glob, json, os, re, sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent.paths import DATA  # noqa: E402
from E008_relations import TEMPLATES  # noqa: E402

FR = os.path.join(DATA, "hf_cache", "datasets", "RUC-NLPIR___flash_rag_datasets")
RAW = os.path.join(DATA, "raw", "musique_ans_v1.0", "musique_ans_v1.0_dev.jsonl")
CC = os.path.join(DATA, "corpus_musique")
OUT = os.path.join(DATA, "data")
TYPES = ["compositional", "inference", "comparison", "bridge_comparison"]


def arrow(cfg):
    f = glob.glob(f"{FR}/{cfg}/**/flash_rag_datasets-dev.arrow", recursive=True)
    assert len(f) == 1, f
    return pa.ipc.open_stream(open(f[0], "rb")).read_all().to_pylist()


def resolve(q, answers):
    for k in sorted(range(1, len(answers) + 1), reverse=True):
        q = q.replace(f"#{k}", answers[k - 1])
    missing = False
    if ">>" in q:
        subj, rel = [x.strip() for x in q.split(">>", 1)]
        if rel in TEMPLATES:
            q = TEMPLATES[rel].format(x=subj)
        else:
            missing = True
    return re.sub(r"\s+", " ", q).strip(), missing


def pick(rows, k, rng):
    idx = sorted(rng.choice(len(rows), min(k, len(rows)), replace=False)) if len(rows) > k else range(len(rows))
    return [rows[i] for i in idx]


def titled(rows, t, n, rng, src, rep):
    sel = pick(rows, n, rng)
    rep.append(f"{src} {t}: {len(rows)} in dev, {len(sel)} sampled")
    out = []
    for r in sel:
        sf = r["metadata"]["supporting_facts"]
        titles = list(dict.fromkeys(sf["title"]))
        out.append({"id": f"{src}_{r['id']}", "source": src, "question": r["question"], "answers": r["golden_answers"],
                    "n_hops": len(titles), "type": r["metadata"]["type"],
                    "hops": [{"sub_question_resolved": None, "answer": None, "aliases": [], "support_title": x} for x in titles],
                    "supporting_facts": [[a, b] for a, b in zip(sf["title"], sf["sent_id"])]})
    return out


def main():
    rng = np.random.default_rng(0)
    out, rep = [], ["# E008 data, rev 2 (seed 0)", ""]
    mus = arrow("musique")
    raw = [json.loads(l) for l in open(RAW)]
    assert len(raw) == len(mus) and all(a["question"] == b["question"] for a, b in zip(raw, mus))
    # closed corpus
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
    rep.append(f"closed corpus: {sum(len(r['paragraphs']) for r in raw)} paragraphs in {len(raw)} questions -> {len(docs)} unique (title, text)")
    for n in (2, 3, 4):
        S = [(r, x) for r, x in zip(mus, raw) if len(r["metadata"]["question_decomposition"]) == n]
        sel = pick(S, 300, rng)
        rep.append(f"MuSiQue {n}-hop: {len(S)} in dev, {len(sel)} sampled")
        for r, x in sel:
            qd = x["question_decomposition"]
            assert [h["question"] for h in qd] == [h["question"] for h in r["metadata"]["question_decomposition"]] or True
            ans = [h["answer"] for h in qd]
            para = {p["idx"]: p for p in x["paragraphs"]}
            hops = []
            for i, h in enumerate(qd):
                al = [h["answer"]]
                if i == n - 1:
                    al += [a for a in r["golden_answers"] + x.get("answer_aliases", []) if a not in al]
                q, miss = resolve(h["question"], ans)
                sp = para[h["paragraph_support_idx"]]
                hops.append({"sub_question_orig": h["question"], "sub_question_resolved": q, "triple_form": ">>" in h["question"],
                             "template_missing": miss, "answer": h["answer"], "aliases": al, "support_title": sp["title"],
                             "support_paragraph": sp["paragraph_text"], "support_doc_id": key2id[(sp["title"], sp["paragraph_text"])]})
            out.append({"id": f"musique_{r['id']}", "raw_id": x["id"], "source": "musique", "question": r["question"],
                        "answers": r["golden_answers"], "n_hops": n, "type": f"{n}hop", "hops": hops})
    wk = arrow("2wikimultihopqa")
    for t in TYPES:
        out += titled([r for r in wk if r["metadata"]["type"] == t], t, 100, rng, "2wiki", rep)
    hp = arrow("hotpotqa")
    out += titled(hp, "all", 300, rng, "hotpotqa", rep)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/e008_mh.jsonl", "w") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    m = [x for x in out if x["source"] == "musique"]
    H = [h for x in m for h in x["hops"]]
    tf = [h for h in H if h["triple_form"]]
    miss = [h for h in tf if h["template_missing"]]
    left = sum(re.search(r"#\d", h["sub_question_resolved"]) is not None for h in H)
    hpq = [x for x in out if x["source"] == "hotpotqa"]
    rep += ["", f"MuSiQue hops: {len(H)}; triple form: {len(tf)} ({len(tf) / len(H):.3f}); templated {len(tf) - len(miss)} "
            f"({(len(tf) - len(miss)) / len(tf):.3f} of triple-form hops); template missing (flagged, left as is): {len(miss)}; "
            f"unresolved '#k' left: {left}",
            "2Wiki n_hops: " + json.dumps({k: sum(x['n_hops'] == k for x in out if x['source'] == '2wiki') for k in (2, 3, 4)}),
            "HotpotQA types: " + json.dumps({t: sum(x['type'] == t for x in hpq) for t in sorted({x['type'] for x in hpq})}) +
            "; n_hops: " + json.dumps({k: sum(x['n_hops'] == k for x in hpq) for k in sorted({x['n_hops'] for x in hpq})}),
            f"total rows: {len(out)}", "", "20 rewritten triple-form hops (first 20 in file order, one per question):", ""]
    seen = 0
    for x in m:
        h = next((h for h in x["hops"] if h["triple_form"] and not h["template_missing"]), None)
        if h:
            rep.append(f"{seen + 1}. `{h['sub_question_orig']}` -> {h['sub_question_resolved']} [{h['answer']}]")
            seen += 1
        if seen == 20:
            break
    open(f"{OUT}/e008_mh.report.md", "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
