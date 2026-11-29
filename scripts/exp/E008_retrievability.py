#!/usr/bin/env python
"""E008 retrievability (no model), rev 2 (2026-11-28).

  .venv-verl/bin/python scripts/exp/E008_retrievability.py

MuSiQue (rev 2 items 1-2): every hop's resolved gold sub-question (rev-2 templated form) -> the closed-corpus server
(localhost:8001: e5-base-v2 over the 21,100 MuSiQue-Ans dev paragraphs, exact Flat index, top-3). Two rules:
  alias rule    a hop alias occurs in a retrieved passage (normalized substring, cover_match's normalization);
  support rule  the hop's gold support paragraph (support_doc_id) is among the 3 retrieved documents.
  all_retrievable (per question and rule) = every hop retrievable. Stop rule (rev 2): any hop position < 0.8.
2Wiki and HotpotQA (rev 2 item 4, "simpler" variant): every supporting-fact title as a title-only query -> wiki-18
server (localhost:8000, top-3); reachable = that title among the 3 retrieved titles (exact after stripping quotes;
also case- and punctuation-normalized). No stop rule.
Flags (Erfan 2026-11-28): fully_retrievable_alias / fully_retrievable_support per question (MuSiQue: every hop by the\nalias / support rule; 2Wiki / HotpotQA: every supporting title reachable, normalized, for both).\nOutput: $DATA_ROOT/logs/E008/retrievability/{hops.jsonl (MuSiQue), titles.jsonl (2Wiki, HotpotQA), flags.jsonl, report.md};
rev-1 files (wiki-18, rev-1 sub-questions) kept as *.rev1.*.
"""
import json, os, sys

import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from agent.paths import DATA  # noqa: E402
from agent.qa_metrics import normalize_answer  # noqa: E402

WIKI, CLOSED = "http://127.0.0.1:8000", "http://127.0.0.1:8001"
OUT = os.path.join(DATA, "logs", "E008", "retrievability")


def fields(h):
    d = h.get("document", h)
    title, _, text = d["contents"].partition("\n")
    return str(d.get("id")), title.strip('"'), text


def covered(aliases, texts):
    T = [normalize_answer(t) for t in texts]
    return any(normalize_answer(a) and normalize_answer(a) in t for a in aliases for t in T)


def query(url, qs):
    out = []
    for s in range(0, len(qs), 64):
        out += requests.post(f"{url}/retrieve", json={"queries": qs[s:s + 64], "topk": 3, "return_scores": False}, timeout=600).json()["result"]
    return out


def main():
    rows = [json.loads(l) for l in open(os.path.join(DATA, "data", "e008_mh.jsonl"))]
    os.makedirs(OUT, exist_ok=True)
    for f in ("hops.jsonl", "report.md"):
        if os.path.exists(f"{OUT}/{f}") and not os.path.exists(f"{OUT}/{f.replace('.', '.rev1.')}"):
            os.rename(f"{OUT}/{f}", f"{OUT}/{f.replace('.', '.rev1.')}")
    items = [(r, i, h) for r in rows if r["source"] == "musique" for i, h in enumerate(r["hops"])]
    R = query(CLOSED, [h["sub_question_resolved"] for _, _, h in items])
    res = []
    for (r, i, h), hits in zip(items, R):
        F = [fields(x) for x in hits]
        res.append({"id": r["id"], "n_hops": r["n_hops"], "hop": i + 1, "query": h["sub_question_resolved"], "aliases": h["aliases"],
                    "doc_ids": [x[0] for x in F], "titles": [x[1] for x in F],
                    "retrievable": covered(h["aliases"], [x[1] + " " + x[2] for x in F]),
                    "support_retrieved": str(h["support_doc_id"]) in [x[0] for x in F]})
    with open(f"{OUT}/hops.jsonl", "w") as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    L = ["# E008 retrievability, rev 2", "", "## MuSiQue, closed corpus (localhost:8001, top-3; resolved gold sub-question)", ""]
    for rule, key in (("alias rule", "retrievable"), ("support-paragraph rule", "support_retrieved")):
        L += [f"### {rule}", "", "| hops | hop 1 | hop 2 | hop 3 | hop 4 | all hops retrievable (questions) |", "|---|---|---|---|---|---|"]
        for n in (2, 3, 4, "pooled"):
            cells = []
            for k in range(1, 5):
                v = [x[key] for x in res if (n == "pooled" or x["n_hops"] == n) and x["hop"] == k]
                cells.append(f"{sum(v) / len(v):.3f} ({len(v)})" if v else "—")
            q = {}
            for x in res:
                if n == "pooled" or x["n_hops"] == n:
                    q[x["id"]] = q.get(x["id"], True) and x[key]
            L.append(f"| {n} | " + " | ".join(cells) + f" | {sum(q.values()) / len(q):.3f} ({len(q)}) |")
        L.append("")
    # 2Wiki / HotpotQA title-only
    titems = [(r, h["support_title"]) for r in rows if r["source"] in ("2wiki", "hotpotqa") for h in r["hops"]]
    TR = query(WIKI, [t for _, t in titems])
    tres = []
    nt = lambda s: normalize_answer(s.strip('"'))
    for (r, t), hits in zip(titems, TR):
        got = [fields(x)[1] for x in hits]
        tres.append({"id": r["id"], "source": r["source"], "type": r["type"], "title": t, "titles": got,
                     "reachable": t.strip('"') in got, "reachable_norm": nt(t) in [nt(g) for g in got]})
    with open(f"{OUT}/titles.jsonl", "w") as f:
        for x in tres:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    L += ["## 2Wiki and HotpotQA, wiki-18 (localhost:8000, top-3): supporting-fact title as a title-only query", "",
          "| source | type | n questions | n titles | title reachable (exact) | title reachable (normalized) | all titles reachable (normalized, questions) |",
          "|---|---|---|---|---|---|---|"]
    for src in ("2wiki", "hotpotqa"):
        types = sorted({x["type"] for x in tres if x["source"] == src})
        for t in types + ["all"]:
            X = [x for x in tres if x["source"] == src and (t == "all" or x["type"] == t)]
            q = {}
            for x in X:
                q[x["id"]] = q.get(x["id"], True) and x["reachable_norm"]
            L.append(f"| {src} | {t} | {len(q)} | {len(X)} | {sum(x['reachable'] for x in X) / len(X):.3f} | "
                     f"{sum(x['reachable_norm'] for x in X) / len(X):.3f} | {sum(q.values()) / len(q):.3f} |")
    # per-question flags (Erfan, 2026-11-28): MuSiQue closed corpus alias / support rule; 2Wiki / HotpotQA title rule
    # (every supporting title reachable, normalized) for both flags
    fl = {}
    for x in res:
        a_, s_ = fl.get(x["id"], (True, True))
        fl[x["id"]] = (a_ and x["retrievable"], s_ and x["support_retrieved"])
    for x in tres:
        a_, s_ = fl.get(x["id"], (True, True))
        fl[x["id"]] = (a_ and x["reachable_norm"], s_ and x["reachable_norm"])
    with open(f"{OUT}/flags.jsonl", "w") as f:
        for r in rows:
            a_, s_ = fl[r["id"]]
            f.write(json.dumps({"id": r["id"], "source": r["source"], "n_hops": r["n_hops"], "type": r["type"],
                                "fully_retrievable_alias": a_, "fully_retrievable_support": s_}) + "\n")
    L += ["", "## Per-question flags (flags.jsonl)", "", "| source | n | fully_retrievable_alias | fully_retrievable_support |", "|---|---|---|---|"]
    for src in ("musique", "2wiki", "hotpotqa"):
        X = [fl[r["id"]] for r in rows if r["source"] == src]
        L.append(f"| {src} | {len(X)} | {sum(a for a, _ in X)} | {sum(b for _, b in X)} |")
    open(f"{OUT}/report.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
