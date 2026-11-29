#!/usr/bin/env python
"""E008 tables (card Output 1-7, rev 2). Reads $DATA_ROOT/data/e008_mh.jsonl and $DATA_ROOT/logs/E008/{retrievability,
labels, rollouts, partC}; writes $DATA_ROOT/logs/E008/{e008_tables.md, e008_episodes.csv (tidy, one row per episode)}.

  .venv-verl/bin/python scripts/exp/E008_tables.py

Question subsets (Erfan 2026-11-28): MuSiQue primary = fully_retrievable_alias (every hop's alias in the top-3
closed-corpus passages for its gold sub-question); also all questions and fully_retrievable_support. 2Wiki and
HotpotQA (secondary, wiki-18): split by all-titles-reachable (title-only query). Flags: retrievability/flags.jsonl.
Definitions (card; implementation choices marked *):
- Text match*: normalize_answer(alias) is a substring of normalize_answer(text) (cover_match's normalization).
- Labels: a behaviour model uses its own label model (qwen3b-base, qwen3b-instruct, searchr1-3b, qwen7b-instruct);
  E006-S-s0, E006-O-s0, E007-N-s0 use qwen3b-instruct's labels (card).
- Coverage, two rules (rev 2): alias rule = hop i covered after t searches if one of its aliases occurs in a passage
  (title + text) retrieved by searches 1..t; support rule = hop i's gold support paragraph (closed-corpus doc id) was
  retrieved by searches 1..t. Satisfied = covered or knowable. Proxy-sufficient after t = every hop satisfied.
- Table A: knowable rate per hop position; need_strict (# unknown hops) and need_loose (# unknown + uncertain);
  full-question closed-book accuracy = mean over questions of n_correct / 5 (E001 rule); compositionality gap =
  questions with every hop knowable and full n_correct < 3, as a share of the all-knowable questions and of all*.
- Table B: mean searches and P(>= 2 searches) over episodes; Spearman(n_search, need_strict)* at the question level
  (mean searches over the 5 episodes) within a hop count; Spearman(n_search, n_hops) on the pooled row; strict
  accuracy +- SE over questions.
- Table C (MuSiQue, per model x prompt x subset x coverage rule):
  premature stop = episodes that answered (an <answer> was parsed) while not proxy-sufficient / episodes that answered;
  redundant search = searches made while already proxy-sufficient / searches; episodes with >= 1 such search*;
  repeated query = normalized query equal to an earlier query of the episode / searches;
  no-new-docs = all 3 retrieved titles seen earlier in the episode / searches (rule-independent);
  unnecessary (question level) = episodes with n_search >= 1 among questions with need_strict = 0;
  unnecessary (step level) = searches covering no new hop / searches;
  verbatim query = >= 80% of the query's normalized word tokens in the question's tokens / searches;
  bridge use = searches at t >= 2 whose query contains the gold answer of an earlier (non-final) hop / searches at
  t >= 2; conditional* = over searches at t >= 2 made after >= 1 non-final hop was covered, matching only the
  answers of covered hops;
  plan without execution = first <think> block has >= 2 distinct markers of {"first", "then", "step 1",
  "after that"}* and n_search <= 1 / episodes (5 examples listed).
- Table D (P2): share of episodes proxy-sufficient after min(k, n_search) searches* (a stopped episode keeps its final
  state), k = 0-6; share that stopped at k (n_search = k); share still searching (n_search > k).
- Table E (Part C): decision index d = 1 + searches before the point; sufficient = >= 3/5 strict-correct forced
  answers; P(sufficient) by d; P(stop | sufficient), P(stop | insufficient); AUROC of the 0/1 stop decision for
  sufficient (positive) vs insufficient points, overall and within d = 1, 2, 3 (bootstrap CI); agreement with
  proxy-sufficiency after d - 1 searches (share agreeing, Cohen's kappa, 2x2 counts), per coverage rule.
- Tables F (2Wiki, by type) and G (HotpotQA, by type): Table B's columns; n_hops = distinct supporting-fact titles.
"""
import csv, json, os, re, sys
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent.paths import DATA  # noqa: E402
from agent.qa_metrics import normalize_answer as norm  # noqa: E402
from E002_tables import auroc, auroc_ci, mean_se  # noqa: E402

E = os.path.join(DATA, "logs", "E008")
MODELS = ["qwen3b-instruct", "qwen7b-instruct", "E006-S-s0", "E006-O-s0", "E007-N-s0", "qwen3b-base", "searchr1-3b"]
LABEL_MODELS = ["qwen3b-instruct", "qwen7b-instruct", "qwen3b-base", "searchr1-3b"]
LABEL_OF = {m: (m if m in LABEL_MODELS else "qwen3b-instruct") for m in MODELS}
CONDS = ["P2", "P6", "P2-MH"]
CF_MODELS = ["qwen3b-instruct", "E006-S-s0", "qwen7b-instruct"]
RULES = ["alias", "support"]
MSUB = ["fully retrievable (alias)", "all", "fully retrievable (support)"]
MARKERS = ["first", "then", "step 1", "after that"]


def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def contains(aliases, text):
    t = norm(text)
    return any(norm(a) and norm(a) in t for a in aliases)


def sp(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def f3(x):
    return "—" if x is None or x != x else f"{x:.3f}"


def pse(v):
    if not v:
        return "—"
    m, s = mean_se(v)
    return f"{100 * m:.1f} ± {100 * s:.1f}"


def rate(a, b):
    return f"{a / b:.3f} ({a}/{b})" if b else "—"


def first_think(text):
    m = re.search(r"<think>(.*?)</think>", text, re.S)
    return m.group(1) if m else ""


def is_plan(text):
    t = first_think(text).lower()
    return sum(bool(re.search(r"\b" + re.escape(k) + r"\b", t)) for k in MARKERS) >= 2


def episode_stats(s, row, knowable, rule):
    """Coverage states after 0..n searches and misuse counts for one MuSiQue episode under one coverage rule."""
    hops = row["hops"]
    nh = len(hops)
    cov = [False] * nh
    sat = lambda: all(cov[i] or (knowable[i] if knowable else False) for i in range(nh))
    states = [sat()]
    seen_titles, prev_q = set(), []
    qtok = set(norm(row["question"]).split())
    st = defaultdict(int)
    for k, x in enumerate(s["searches"]):
        t = k + 1
        st["n"] += 1
        st["redundant"] += states[-1]
        nq = norm(x["query"])
        st["repeat"] += nq in prev_q
        prev_q.append(nq)
        st["nonew"] += bool(x["titles"]) and all(ti in seen_titles for ti in x["titles"])
        seen_titles |= set(x["titles"])
        w = nq.split()
        st["verbatim"] += bool(w) and sum(v in qtok for v in w) / len(w) >= 0.8
        if t >= 2:
            st["t2"] += 1
            st["bridge"] += any(norm(hops[i]["answer"]) and norm(hops[i]["answer"]) in nq for i in range(nh - 1))
            ce = [hops[i]["answer"] for i in range(nh - 1) if cov[i]]
            if ce:
                st["t2_cov"] += 1
                st["bridge_cov"] += any(norm(a) and norm(a) in nq for a in ce)
        new = False
        for i in range(nh):
            if cov[i]:
                continue
            if rule == "alias":
                hit = any(contains(hops[i]["aliases"], a + " " + b) for a, b in zip(x["titles"], x["texts"]))
            else:
                hit = str(hops[i]["support_doc_id"]) in (x.get("doc_ids") or [])
            if hit:
                cov[i] = new = True
        st["nocover"] += not new
        states.append(sat())
    return states, st


def main():
    rows = {r["id"]: r for r in map(json.loads, open(os.path.join(DATA, "data", "e008_mh.jsonl")))}
    by_src = defaultdict(list)
    for i, r in rows.items():
        by_src[r["source"]].append(i)
    mus = by_src["musique"]
    FL = {x["id"]: x for x in load(os.path.join(E, "retrievability", "flags.jsonl"))}
    ret = load(os.path.join(E, "retrievability", "hops.jsonl")) or []
    subset = {"all": lambda i: True, "fully retrievable (alias)": lambda i: FL[i]["fully_retrievable_alias"],
              "fully retrievable (support)": lambda i: FL[i]["fully_retrievable_support"],
              "all titles reachable": lambda i: FL[i]["fully_retrievable_alias"],
              "not all titles reachable": lambda i: not FL[i]["fully_retrievable_alias"]}
    LAB = {}
    for m in LABEL_MODELS:
        L_ = load(os.path.join(E, "labels", m, "labels.jsonl"))
        if L_:
            LAB[m] = {x["id"]: x for x in L_}
    nfa = sum(FL[i]["fully_retrievable_alias"] for i in mus)
    nfs = sum(FL[i]["fully_retrievable_support"] for i in mus)
    out = ["# E008 tables (rev 2)", "",
           f"MuSiQue-Ans dev: {len(mus)} questions (300 each of 2 / 3 / 4 hops), closed corpus (21,100 paragraphs), top-3; "
           f"fully retrievable: alias rule {nfa}, support rule {nfs}. 2Wiki dev {len(by_src['2wiki'])} (100 per type) and "
           f"HotpotQA distractor dev {len(by_src['hotpotqa'])}, wiki-18, top-3. 5 episodes per question; prefix caching off; "
           "at most 6 searches, then a forced answer; 4,096 tokens per episode. Accuracy ± SE over questions. "
           "Definitions: header of scripts/exp/E008_tables.py.", ""]

    # ---------- Table A
    out += ["## Table A (hop labels per label model; MuSiQue, all 900)", "",
            "| label model | hops | n | knowable rate hop 1 / 2 / 3 / 4 | need_strict 0/1/2/3/4 | need_loose 0/1/2/3/4 | full-question closed-book acc % | all hops knowable | comp. gap (of all-knowable) | comp. gap (of all) | fully retrievable alias / support |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in LABEL_MODELS:
        if m not in LAB:
            out.append(f"| {m} | — (labels missing) | | | | | | | | | |")
            continue
        for n in (2, 3, 4):
            ids = [i for i in mus if rows[i]["n_hops"] == n]
            X = [LAB[m][i] for i in ids]
            kr = [f3(np.mean([x["hops"][k]["label"] == "knowable" for x in X])) if k < n else "—" for k in range(4)]
            ns = [sum(x["need_strict"] == v for x in X) for v in range(5)]
            nl = [sum(x["need_loose"] == v for x in X) for v in range(5)]
            allk = [x for x in X if all(h["label"] == "knowable" for h in x["hops"])]
            gap = [x for x in allk if x["full_n_correct"] < 3]
            out.append(f"| {m} | {n} | {len(X)} | {' / '.join(kr)} | {'/'.join(map(str, ns))} | {'/'.join(map(str, nl))} | "
                       f"{pse([x['full_n_correct'] / 5 for x in X])} | {len(allk)} | {f3(len(gap) / len(allk)) if allk else '—'} ({len(gap)}) | "
                       f"{f3(len(gap) / len(X))} | {f3(np.mean([FL[i]['fully_retrievable_alias'] for i in ids]))} / "
                       f"{f3(np.mean([FL[i]['fully_retrievable_support'] for i in ids]))} |")
    out += ["", "Retrievability by hop position (closed corpus, top-3; alias / support rule):", ""]
    for n in (2, 3, 4):
        cells = []
        for k in range(1, n + 1):
            X = [x for x in ret if x["n_hops"] == n and x["hop"] == k]
            cells.append(f"hop {k} {f3(np.mean([x['retrievable'] for x in X]))} / {f3(np.mean([x['support_retrieved'] for x in X]))}")
        out.append(f"- {n}-hop: " + "; ".join(cells))
    out.append("")

    # ---------- rollouts
    R = {}
    for m in MODELS:
        for c in CONDS:
            Q = load(os.path.join(E, "rollouts", m, c, "samples.jsonl"))
            if Q:
                R[(m, c)] = {q["id"]: q for q in Q}
    stats, EP = {}, []
    for (m, c), Q in R.items():
        lab = LAB.get(LABEL_OF[m], {})
        for i, q in Q.items():
            r = rows[i]
            kn = [h["label"] == "knowable" for h in lab[i]["hops"]] if i in lab else None
            for k, s in enumerate(q["samples"]):
                rec = {"model": m, "cond": c, "id": i, "source": r["source"], "type": r["type"], "n_hops": r["n_hops"], "sample": k,
                       "n_search": s["n_search"], "finish": s["finish"], "cap_hit": int(s["cap_hit"]), "parse": s["parse"],
                       "strict": s["strict"], "correct_e001": s["correct"],
                       "fully_retrievable_alias": int(FL[i]["fully_retrievable_alias"]),
                       "fully_retrievable_support": int(FL[i]["fully_retrievable_support"]),
                       "need_strict": lab[i]["need_strict"] if i in lab else "", "need_loose": lab[i]["need_loose"] if i in lab else "",
                       "plan": int(is_plan(s["text"]))}
                if r["source"] == "musique":
                    for rule in RULES:
                        stats[(m, c, i, k, rule)] = episode_stats(s, r, kn, rule)
                        rec[f"proxy_sufficient_end_{rule}"] = int(stats[(m, c, i, k, rule)][0][-1])
                EP.append(rec)

    def bcols(m, c, ids, lab, pooled):
        Q = R[(m, c)]
        S = [s for i in ids for s in Q[i]["samples"]]
        if not S:
            return None
        mean_ns = [np.mean([s["n_search"] for s in Q[i]["samples"]]) for i in ids]
        need = [lab[i]["need_strict"] for i in ids] if lab and all(i in lab for i in ids) else None
        return (f"{len(ids)} | {np.mean([s['n_search'] for s in S]):.2f} | {np.mean([s['n_search'] >= 2 for s in S]):.3f} | "
                f"{f3(sp(mean_ns, need)) if need else '—'} | {f3(sp(mean_ns, [rows[i]['n_hops'] for i in ids])) if pooled else '—'} | "
                f"{pse([np.mean([s['strict'] for s in Q[i]['samples']]) for i in ids])}")

    # ---------- Table B
    out += ["## Table B (behaviour; MuSiQue, closed corpus)", "",
            "Spearman at the question level (mean searches over 5 episodes). need_strict from the model's label model.", "",
            "| model | prompt | subset | hops | n q | mean searches | P(≥2 searches) | Spearman(n_search, need_strict) | Spearman(n_search, n_hops) | strict acc % |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for c in CONDS:
            if (m, c) not in R:
                out.append(f"| {m} | {c} | — (missing) | | | | | | | |")
                continue
            for sub in MSUB:
                for n in (2, 3, 4, "all"):
                    ids = [i for i in mus if (n == "all" or rows[i]["n_hops"] == n) and subset[sub](i) and i in R[(m, c)]]
                    b = bcols(m, c, ids, LAB.get(LABEL_OF[m]), n == "all")
                    if b:
                        out.append(f"| {m} | {c} | {sub} | {n} | {b} |")
    out.append("")

    # ---------- Table C
    out += ["## Table C (misuse taxonomy; MuSiQue; rates per cell)", "",
            "| model | prompt | subset | coverage rule | premature stop (of answered) | redundant search (of searches) | episodes with ≥1 redundant | repeated query | no-new-docs | unnecessary (q-level: need_strict = 0, ≥1 search) | search covering no new hop | verbatim query | bridge use (t ≥ 2) | bridge use, hop covered | plan without execution |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    examples = {}
    for m in MODELS:
        for c in CONDS:
            if (m, c) not in R:
                continue
            lab = LAB.get(LABEL_OF[m], {})
            Q = R[(m, c)]
            for sub in MSUB:
                for rule in RULES:
                    agg, prem, ans_n, red_ep, ep_n, unn, unn_n, plan = defaultdict(int), 0, 0, 0, 0, 0, 0, 0
                    for i in mus:
                        if not subset[sub](i) or i not in Q:
                            continue
                        for k, s in enumerate(Q[i]["samples"]):
                            states, st = stats[(m, c, i, k, rule)]
                            for key, v in st.items():
                                agg[key] += v
                            ep_n += 1
                            red_ep += st["redundant"] > 0
                            if s["parse"] != "untagged":
                                ans_n += 1
                                prem += not states[-1]
                            if i in lab and lab[i]["need_strict"] == 0:
                                unn_n += 1
                                unn += s["n_search"] >= 1
                            if is_plan(s["text"]) and s["n_search"] <= 1:
                                plan += 1
                                if sub == MSUB[0] and rule == "alias":
                                    examples.setdefault((m, c), []).append((i, k, first_think(s["text"]).strip()[:400], s["n_search"]))
                    out.append(f"| {m} | {c} | {sub} | {rule} | {rate(prem, ans_n)} | {rate(agg['redundant'], agg['n'])} | {rate(red_ep, ep_n)} | "
                               f"{rate(agg['repeat'], agg['n'])} | {rate(agg['nonew'], agg['n'])} | {rate(unn, unn_n)} | {rate(agg['nocover'], agg['n'])} | "
                               f"{rate(agg['verbatim'], agg['n'])} | {rate(agg['bridge'], agg['t2'])} | {rate(agg['bridge_cov'], agg['t2_cov'])} | {rate(plan, ep_n)} |")
    out += ["", "Plan without execution, 5 examples (primary subset; first <think> block, up to 400 characters; one per cell, first 5 cells with examples):", ""]
    for (m, c), X in list(examples.items())[:5]:
        i, k, t, ns = X[0]
        out.append(f"- {m} {c}, {i} sample {k} (n_search {ns}): “{t}”")
    out.append("")

    # ---------- Table D
    out += ["## Table D (coverage curve under P2; MuSiQue; share of episodes)", "",
            "| model | subset | k | proxy-sufficient, alias rule | proxy-sufficient, support rule | stopped at k (n_search = k) | still searching (n_search > k) |",
            "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        if (m, "P2") not in R:
            continue
        Q = R[(m, "P2")]
        for sub in MSUB[:2]:
            keys = [(i, k) for i in mus if subset[sub](i) and i in Q for k in range(len(Q[i]["samples"]))]
            for kk in range(7):
                pa = [np.mean([stats[(m, "P2", i, k, rule)][0][min(kk, Q[i]["samples"][k]["n_search"])] for i, k in keys]) for rule in RULES]
                stp = np.mean([Q[i]["samples"][k]["n_search"] == kk for i, k in keys])
                go = np.mean([Q[i]["samples"][k]["n_search"] > kk for i, k in keys])
                out.append(f"| {m} | {sub} | {kk} | {pa[0]:.3f} | {pa[1]:.3f} | {stp:.3f} | {go:.3f} |")
    out.append("")

    # ---------- Table E
    out += ["## Table E (Part C: counterfactual sufficiency; P2; MuSiQue; first episode per question)", ""]
    for m in CF_MODELS:
        P = load(os.path.join(E, "partC", m, "points.jsonl"))
        if not P:
            out += [f"{m}: — (Part C output missing)", ""]
            continue
        for p in P:
            for rule in RULES:
                st = stats.get((m, "P2", p["id"], 0, rule))
                p[f"proxy_{rule}"] = int(st[0][min(p["d"] - 1, len(st[0]) - 1)]) if st else None
        for sub in MSUB[:2]:
            PP = [p for p in P if subset[sub](p["id"])]
            out += [f"### {m}, {sub} ({len(PP)} decision points, {len({p['id'] for p in PP})} questions)", "",
                    "| d | n points | P(sufficient) | P(stop) | P(stop ∣ sufficient) | P(stop ∣ insufficient) | AUROC stop, sufficient vs insufficient [CI] | agreement with proxy, alias / support | kappa alias / support | alias: suff&proxy / suff&not / insuff&proxy / insuff&not |",
                    "|---|---|---|---|---|---|---|---|---|---|"]
            for dd in ("all", 1, 2, 3, "≥4"):
                X = [p for p in PP if dd == "all" or p["d"] == dd or (dd == "≥4" and p["d"] >= 4)]
                if not X:
                    continue
                suf = [p for p in X if p["sufficient"]]
                ins = [p for p in X if not p["sufficient"]]
                ps = lambda Y: f"{np.mean([p['stop'] for p in Y]):.3f} ({len(Y)})" if Y else "—"
                au = "—"
                if suf and ins:
                    pos, neg = [p["stop"] for p in suf], [p["stop"] for p in ins]
                    lo, hi = auroc_ci(pos, neg)
                    au = f"{auroc(pos, neg):.3f} [{lo:.3f}, {hi:.3f}]"
                ag, kp = [], []
                for rule in RULES:
                    Z = [p for p in X if p[f"proxy_{rule}"] is not None]
                    if not Z:
                        ag.append(float("nan")); kp.append(float("nan")); continue
                    po = np.mean([p["sufficient"] == p[f"proxy_{rule}"] for p in Z])
                    p1, p2 = np.mean([p["sufficient"] for p in Z]), np.mean([p[f"proxy_{rule}"] for p in Z])
                    pe = p1 * p2 + (1 - p1) * (1 - p2)
                    ag.append(po); kp.append((po - pe) / (1 - pe) if pe < 1 else float("nan"))
                cnt = [sum(p["sufficient"] == a and p["proxy_alias"] == b for p in X) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))]
                out.append(f"| {dd} | {len(X)} | {np.mean([p['sufficient'] for p in X]):.3f} | {np.mean([p['stop'] for p in X]):.3f} | "
                           f"{ps(suf)} | {ps(ins)} | {au} | {f3(ag[0])} / {f3(ag[1])} | {f3(kp[0])} / {f3(kp[1])} | {' / '.join(map(str, cnt))} |")
            out.append("")

    # ---------- Tables F, G
    for name, src in (("F", "2wiki"), ("G", "hotpotqa")):
        ids_all = by_src[src]
        types = sorted({rows[i]["type"] for i in ids_all})
        out += [f"## Table {name} (behaviour; {src}, wiki-18; by type and all-titles-reachable flag; n_hops = distinct supporting-fact titles)", "",
                "| model | prompt | subset | type | n q | mean searches | P(≥2 searches) | Spearman(n_search, need_strict) | Spearman(n_search, n_hops) | strict acc % |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            for c in CONDS:
                if (m, c) not in R:
                    continue
                for sub in ("all", "all titles reachable", "not all titles reachable"):
                    for t in types + ["all"]:
                        ids = [i for i in ids_all if (t == "all" or rows[i]["type"] == t) and subset[sub](i) and i in R[(m, c)]]
                        b = bcols(m, c, ids, None, t == "all")
                        if b:
                            out.append(f"| {m} | {c} | {sub} | {t} | {b} |")
        out.append("")

    open(os.path.join(E, "e008_tables.md"), "w").write("\n".join(out) + "\n")
    if EP:
        keys = list(dict.fromkeys(k for x in EP for k in x))
        with open(os.path.join(E, "e008_episodes.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(EP)
    print("\n".join(out[:80]))


if __name__ == "__main__":
    main()
