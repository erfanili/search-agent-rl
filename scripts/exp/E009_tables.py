#!/usr/bin/env python
"""E009 tables (card Output 1-6). Reads $DATA_ROOT/logs/E009/{partA, partB} and E008 outputs; writes
$DATA_ROOT/logs/E009/{e009_tables.md, partA_episodes.csv, partB_points.csv, partA_<model>.png}.

  .venv-verl/bin/python scripts/exp/E009_tables.py [--pilot]

Definitions (card; implementation choices marked *):
- Accuracy: strict rule (alias_match_strict), primary; E001 rule also reported. Per question = mean over its 5 samples;
  cell = mean ± SE over questions. k = 0 is the closed-book cell (CB), shared by OWN / GOLDQ / GOLDDOC.
- Free accuracy and mean searches: E008 P2 rollouts (5 episodes, free stopping, at most 6 searches) on the same questions.
- Coverage per hop (Part A): hop i covered in an episode if, under the alias rule, one of its aliases occurs in a
  retrieved passage (title + text), or, under the support rule, its support paragraph's closed-corpus id was retrieved.
- OWN-k query stats: verbatim = >= 80% of the query's normalized words in the question (E008 rule) / searches;
  bridge = searches at t >= 2 whose query contains the gold answer of an earlier hop (hops 1 .. t-1)* / searches at t >= 2.
- Table A2 at k = n_hops: GOLDDOC - GOLDQ (retrieval / ranking loss), GOLDQ - OWN (query-formation loss),
  100 - GOLDDOC (reading / reasoning loss); differences paired per question, mean ± SE over questions.
- Part B points (E009_points.py): non-forced decision points only* (forced points, where the environment wrote the
  tag after 6 searches, are counted but not analysed). Label (a) sufficient = >= 3/5 strict-correct forced answers.
- Signals, AUROC with sufficient as the positive class: S4 = out-of-fold probability from an L2 logistic regression
  on the last-token hidden state of one layer (StandardScaler + LogisticRegressionCV, C in 1e-4 .. 1e2, inner 5-fold
  StratifiedGroupKFold by question for C, outer 5-fold StratifiedGroupKFold by question; seed 0); S4 fixed = the
  pre-registered layer (24 for 3B, 20 for 7B); S4 best = the layer with the highest overall out-of-fold AUROC*
  (selected on the same out-of-fold scores, as E003). S5 = -(log p(search) - log p(answer)) (a higher margin means
  search, so the sign is flipped for "sufficient"); SC-context = agreement of the 5 forced answers (E003 agreement);
  actual decision = stop (1) / continue (0). AUROC CIs: E002 auroc_ci (bootstrap over points, 1,000).
  Strata: d = 1, 2, 3+; n_hops = 2, 3, 4. Cells with fewer than 30 sufficient points are flagged (†).
- Table B2: logistic regression of stop on [d, sufficient, S4 fixed-layer score]* (d in steps; sufficient 0/1;
  S4 = out-of-fold logit, z-scored over points), unpenalized, coefficients with 95% CIs from 1,000 bootstrap
  resamples of questions.
- Table C (from E008, no new runs): E008 Table C rows (primary subset, both coverage rules) for the 3 models under P2
  and P2-MH; Table D (coverage curve, primary subset) for the 3 models under P2 and P2-MH, computed as in
  E008_tables.py (E008 Table D had P2 only); Spearman(n_search, need_strict) and Spearman(n_search, n_hops) for all
  7 models from E008 Table B (primary subset, pooled over hop counts).
"""
import argparse, csv, json, os, re, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E009_common import E, E8, MODELS, ids, rows_by_id  # noqa: E402
from E002_tables import auroc, auroc_ci, mean_se  # noqa: E402
from E003_tables import agreement  # noqa: E402
from E008_tables import contains, episode_stats, norm  # noqa: E402

CONDS = ["OWN", "GOLDQ", "GOLDDOC"]
FIXED = {36: 24, 28: 20}


def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def pse(v, scale=100):
    if not v:
        return "—"
    m, s = mean_se(v)
    return f"{scale * m:.1f} ± {scale * s:.1f}"


def f3(x):
    return "—" if x is None or x != x else f"{x:.3f}"


def covered(h, s, rule):
    for x in s["searches"]:
        if rule == "alias" and any(contains(h["aliases"], a + " " + b) for a, b in zip(x["titles"], x["texts"])):
            return True
        if rule == "support" and str(h["support_doc_id"]) in (x.get("doc_ids") or []):
            return True
    return False


def probe_oof(X, y, g):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X[tr], y[tr], g[tr]))
        m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 2, 7), cv=inner, scoring="roc_auc",
                                                                 penalty="l2", max_iter=5000, n_jobs=8))
        p[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def acell(score, y, mask):
    s, yy = score[mask], y[mask]
    ok = ~np.isnan(s)
    s, yy = s[ok], yy[ok]
    pos, neg = s[yy == 1], s[yy == 0]
    a = auroc(pos, neg)
    lo, hi = auroc_ci(pos, neg)
    return a, lo, hi, len(pos), len(neg)


def afmt(c):
    a, lo, hi, npos, nneg = c
    if a != a:
        return f"— ({npos}/{nneg})"
    return f"{a:.3f} [{lo:.3f}, {hi:.3f}] ({npos}/{nneg}){' †' if npos < 30 else ''}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    base = os.path.join(E, "pilot") if a.pilot else E
    models = ["qwen3b-instruct"] if a.pilot else MODELS
    R = rows_by_id()
    idsA = ids("partA", a.pilot)
    out = ["# E009 tables" + (" (pilot)" if a.pilot else ""), "",
           f"MuSiQue primary subset (E008 fully_retrievable_alias). Part A: {len(idsA)} questions; Part B: "
           f"{'20' if a.pilot else '628'} questions × 3 episodes (E009_rollout.py, P2). Closed corpus, top-3, prefix caching off. "
           "Accuracy % ± SE over questions. Definitions: header of scripts/exp/E009_tables.py.", ""]

    # ================= Part A
    A, EPA = {}, []
    for m in models:
        X = load(os.path.join(base, "partA", m, "samples.jsonl"))
        if X:
            A[m] = {(x["id"], x["cond"], x["k"]): x for x in X}
    E8R = {m: {q["id"]: q for q in load(os.path.join(E8, "rollouts", m, "P2", "samples.jsonl"))} for m in models}

    def acc(m, i, cond, k, key="strict"):
        x = A[m].get((i, "CB" if k == 0 else cond, k))
        return None if x is None else np.mean([s[key] for s in x["samples"]])

    for key, name in (("strict", "strict rule"), ("correct", "E001 rule")):
        out += [f"## Table A ({name}; accuracy % at OWN-k / GOLDQ-k / GOLDDOC-k; k = 0 closed book)", "",
                "| model | hops | n q | k = 0 (CB) | " + " | ".join(f"k = {k} OWN / GOLDQ / GOLDDOC" for k in range(1, 5)) +
                " | free P2 acc (E008) | free P2 mean searches |", "|---|---|---|---|" + "---|" * 4 + "---|---|"]
        for m in A:
            for h in (2, 3, 4):
                Q = [i for i in idsA if R[i]["n_hops"] == h]
                cells = [pse([acc(m, i, "CB", 0, key) for i in Q if acc(m, i, "CB", 0, key) is not None])]
                for k in range(1, 5):
                    cells.append(" / ".join(pse([v for v in (acc(m, i, c, k, key) for i in Q) if v is not None]) for c in CONDS)
                                 if k <= h else "—")
                fr = [np.mean([s[key] for s in E8R[m][i]["samples"]]) for i in Q]
                fs = [s["n_search"] for i in Q for s in E8R[m][i]["samples"]]
                out.append(f"| {m} | {h} | {len(Q)} | " + " | ".join(cells) + f" | {pse(fr)} | {np.mean(fs):.2f} |")
        out.append("")

    out += ["## Table A2 (gap decomposition at k = n_hops; strict rule; percentage points, paired per question)", "",
            "| model | hops | n q | OWN | GOLDQ | GOLDDOC | GOLDDOC − GOLDQ (retrieval / ranking) | GOLDQ − OWN (query formation) | 100 − GOLDDOC (reading / reasoning) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for m in A:
        for h in (2, 3, 4, "all"):
            Q = [i for i in idsA if h == "all" or R[i]["n_hops"] == h]
            Q = [i for i in Q if all(acc(m, i, c, R[i]["n_hops"]) is not None for c in CONDS)]
            o, g, d = ([acc(m, i, c, R[i]["n_hops"]) for i in Q] for c in CONDS)
            out.append(f"| {m} | {h} | {len(Q)} | {pse(o)} | {pse(g)} | {pse(d)} | {pse([y - x for x, y in zip(g, d)])} | "
                       f"{pse([y - x for x, y in zip(o, g)])} | {pse([1 - y for y in d])} |")
    out.append("")

    out += ["## Table A3 (coverage per hop, alias / support rule, share of episodes; OWN-k query stats)", "",
            "| model | hops | cond | k | hop 1 | hop 2 | hop 3 | hop 4 | parse rate | verbatim query (OWN) | bridge use t ≥ 2 (OWN) |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in A:
        for h in (2, 3, 4):
            Q = [i for i in idsA if R[i]["n_hops"] == h]
            for c in CONDS:
                for k in range(1, h + 1):
                    X = [A[m][(i, c, k)] for i in Q if (i, c, k) in A[m]]
                    S = [(R[x["id"]], s) for x in X for s in x["samples"]]
                    cov = []
                    for j in range(4):
                        if j < h:
                            al = np.mean([covered(r["hops"][j], s, "alias") for r, s in S])
                            su = np.mean([covered(r["hops"][j], s, "support") for r, s in S])
                            cov.append(f"{al:.3f} / {su:.3f}")
                        else:
                            cov.append("—")
                    pr = np.mean([s["parse"] == "closed" for _, s in S])
                    vb = br = "—"
                    if c == "OWN":
                        nv = nq = nb = nt = 0
                        for r, s in S:
                            qt = set(norm(r["question"]).split())
                            for x in s["searches"]:
                                w = norm(x["query"]).split()
                                nq += 1
                                nv += bool(w) and sum(v in qt for v in w) / len(w) >= 0.8
                                if x["t"] >= 2:
                                    nt += 1
                                    nb += any(norm(r["hops"][j]["answer"]) and norm(r["hops"][j]["answer"]) in norm(x["query"])
                                              for j in range(x["t"] - 1))
                        vb, br = f"{nv / nq:.3f} ({nv}/{nq})" if nq else "—", f"{nb / nt:.3f} ({nb}/{nt})" if nt else "—"
                    out.append(f"| {m} | {h} | {c} | {k} | " + " | ".join(cov) + f" | {pr:.3f} | {vb} | {br} |")
    out.append("")
    for m in A:
        for (i, c, k), x in A[m].items():
            r = R[i]
            for j, s in enumerate(x["samples"]):
                rec = {"model": m, "id": i, "n_hops": r["n_hops"], "cond": c, "k": k, "sample": j, "n_search": s["n_search"],
                       "finish": s["finish"], "parse": s["parse"], "strict": s["strict"], "correct_e001": s["correct"]}
                for hh in range(4):
                    rec[f"hop{hh + 1}_cov_alias"] = int(covered(r["hops"][hh], s, "alias")) if hh < r["n_hops"] else ""
                    rec[f"hop{hh + 1}_cov_support"] = int(covered(r["hops"][hh], s, "support")) if hh < r["n_hops"] else ""
                EPA.append(rec)
    if EPA:
        with open(os.path.join(base, "partA_episodes.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(EPA[0]))
            w.writeheader()
            w.writerows(EPA)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for m in A:
            fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
            for p, h in enumerate((2, 3, 4)):
                Q = [i for i in idsA if R[i]["n_hops"] == h]
                for c, col in zip(CONDS, ("#4c72b0", "#dd8452", "#55a868")):
                    ks = list(range(0, h + 1))
                    ms = [mean_se([acc(m, i, c, k) for i in Q if acc(m, i, c, k) is not None]) for k in ks]
                    ax[p].errorbar(ks, [100 * x for x, _ in ms], yerr=[100 * s for _, s in ms], label=c, color=col, marker="o", capsize=3)
                fr = np.mean([np.mean([s["strict"] for s in E8R[m][i]["samples"]]) for i in Q])
                ax[p].axhline(100 * fr, color="grey", ls="--", label="free P2 (E008)")
                ax[p].set_title(f"{h} hops (n = {len(Q)})")
                ax[p].set_xlabel("k (forced searches)")
                ax[p].set_xticks(range(h + 1))
            ax[0].set_ylabel("strict accuracy %")
            ax[0].legend(fontsize=8)
            fig.suptitle(f"E009 Part A, {m}, P2")
            fig.tight_layout()
            fig.savefig(os.path.join(base, f"partA_{m}.png"), dpi=120)
            plt.close(fig)
        out += ["Plots: " + ", ".join(f"partA_{m}.png" for m in A), ""]
    except ImportError:
        out += ["Plots: matplotlib not available", ""]

    # ================= Part B
    tb, tb2, PTS = [], [], []
    for m in models:
        d0 = os.path.join(base, "partB", m)
        P = load(os.path.join(d0, "points.jsonl"))
        if not P or not os.path.exists(os.path.join(d0, "hidden.npz")):
            tb.append(f"| {m} | — (missing) |")
            continue
        S5 = load(os.path.join(d0, "s5.jsonl"))
        Z = np.load(os.path.join(d0, "hidden.npz"))
        layers, H = list(Z["layers"]), Z["H"]
        keep = np.array([not x["forced"] for x in P])
        P = [x for x, k in zip(P, keep) if k]
        S5 = [x for x, k in zip(S5, keep) if k]
        H = H[keep]
        y = np.array([x["sufficient"] for x in P])
        g = np.array([x["id"] for x in P])
        dd = np.array([x["d"] for x in P])
        nh = np.array([x["n_hops"] for x in P])
        stop = np.array([x["stop"] for x in P], float)
        s5 = np.array([np.nan if x["s5"] is None else -x["s5"] for x in S5])
        sc = np.array([agreement(x["samples"]) for x in P])
        oof = {l: probe_oof(H[:, j], y, g) for j, l in enumerate(layers)} if y.sum() >= 5 and (1 - y).sum() >= 5 else {}
        la = {l: auroc(p[y == 1], p[y == 0]) for l, p in oof.items()}
        fixed = FIXED.get(max(layers))
        best = max(la, key=la.get) if la else None
        sig = {}
        if oof:
            sig[f"S4 best (L{best})"] = oof[best]
            sig[f"S4 fixed (L{fixed})"] = oof[fixed]
        sig["S5 −margin"], sig["SC-context"], sig["actual stop"] = s5, sc, stop
        strata = [("all", np.ones(len(y), bool)), ("d = 1", dd == 1), ("d = 2", dd == 2), ("d = 3+", dd >= 3),
                  ("2 hops", nh == 2), ("3 hops", nh == 3), ("4 hops", nh == 4)]
        for sn, msk in strata:
            tb.append(f"| {m} | {sn} | {int(msk.sum())} | {int(y[msk].sum())} | " + " | ".join(afmt(acell(v, y, msk)) for v in sig.values()) + " |")
        tb.append(f"| {m} | S4 AUROC by layer (overall) | | | " + ", ".join(f"L{l} {la[l]:.3f}" for l in layers if l in la) + " | | | | |")
        # B2
        if oof:
            from sklearn.linear_model import LogisticRegression
            pr = np.clip(oof[fixed], 1e-6, 1 - 1e-6)
            lg = np.log(pr / (1 - pr))
            z = (lg - lg.mean()) / lg.std()
            Xr = np.column_stack([dd, y, z])
            fit = lambda X_, y_: LogisticRegression(penalty=None, max_iter=2000).fit(X_, y_)
            f0 = fit(Xr, stop)
            uq = np.unique(g)
            idx = defaultdict(list)
            for k, q in enumerate(g):
                idx[q].append(k)
            rng = np.random.default_rng(0)
            bs = []
            for _ in range(1000):
                sel = np.concatenate([idx[q] for q in rng.choice(uq, len(uq))])
                if len(set(stop[sel])) < 2:
                    continue
                f = fit(Xr[sel], stop[sel])
                bs.append(np.r_[f.intercept_, f.coef_[0]])
            bs = np.array(bs)
            co = np.r_[f0.intercept_, f0.coef_[0]]
            cis = [f"{co[j]:.3f} [{np.percentile(bs[:, j], 2.5):.3f}, {np.percentile(bs[:, j], 97.5):.3f}]" for j in range(4)]
            tb2.append(f"| {m} | {len(y)} | {len(uq)} | {stop.mean():.3f} | " + " | ".join(cis) + f" | {len(bs)} |")
        for k, x in enumerate(P):
            PTS.append({"model": m, "id": x["id"], "ep": x["ep"], "n_hops": x["n_hops"], "d": x["d"], "action": x["action"],
                        "stop": x["stop"], "sufficient": x["sufficient"], "sufficient_e001": x["sufficient_e001"],
                        "n_strict": x["n_strict"], "n_covered": x["n_covered"],
                        "next_hop_covered": "" if x["next_hop_covered"] is None else x["next_hop_covered"],
                        "s5_margin": "" if np.isnan(s5[k]) else -s5[k], "sc_context": sc[k],
                        f"s4_best": oof[best][k] if oof else "", "s4_best_layer": best, f"s4_fixed": oof[fixed][k] if oof else "",
                        "s4_fixed_layer": fixed})
    out += ["## Table B (AUROC, sufficient = positive; non-forced decision points; [95% CI] (n sufficient / n insufficient); † < 30 sufficient)", "",
            "| model | stratum | n points | n sufficient | S4 best layer | S4 fixed layer | S5 −margin | SC-context | actual stop |",
            "|---|---|---|---|---|---|---|---|---|"] + tb + [""]
    out += ["## Table B2 (habit vs state: logistic regression of stop on [d, sufficient, S4 fixed-layer score (z)]; 95% CI over 1,000 question bootstraps)", "",
            "| model | n points | n questions | P(stop) | intercept | d (per step) | sufficient | S4 score (per SD) | bootstrap fits |",
            "|---|---|---|---|---|---|---|---|---|"] + tb2 + [""]
    if PTS:
        with open(os.path.join(base, "partB_points.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(PTS[0]))
            w.writeheader()
            w.writerows(PTS)

    # ================= Table C (E008)
    if not a.pilot:
        T8 = open(os.path.join(E8, "e008_tables.md")).read().split("\n")
        hdr = next(l for l in T8 if l.startswith("| model | prompt | subset | coverage rule | premature stop"))
        out += ["## Table C1 (E008 Table C, misuse taxonomy; primary subset; P2 and P2-MH)", "", hdr,
                "|" + "---|" * (hdr.count("|") - 1)]
        out += [l for l in T8 if any(l.startswith(f"| {m} | {c} | fully retrievable (alias) |") for m in MODELS for c in ("P2", "P2-MH"))]
        out += ["", "## Table C2 (coverage curve as E008 Table D; primary subset; share of episodes)", "",
                "| model | prompt | k | proxy-sufficient, alias rule | proxy-sufficient, support rule | stopped at k | still searching (n_search > k) |",
                "|---|---|---|---|---|---|---|"]
        FL = {x["id"]: x for x in load(os.path.join(E8, "retrievability", "flags.jsonl"))}
        for m in MODELS:
            lm = m if m in ("qwen3b-instruct", "qwen7b-instruct") else "qwen3b-instruct"
            LAB = {x["id"]: x for x in load(os.path.join(E8, "labels", lm, "labels.jsonl"))}
            for c in ("P2", "P2-MH"):
                Q = {q["id"]: q for q in load(os.path.join(E8, "rollouts", m, c, "samples.jsonl")) if q["source"] == "musique"
                     and FL[q["id"]]["fully_retrievable_alias"]}
                st = {}
                for i, q in Q.items():
                    kn = [h["label"] == "knowable" for h in LAB[i]["hops"]]
                    for k, s in enumerate(q["samples"]):
                        for rule in ("alias", "support"):
                            st[(i, k, rule)] = episode_stats(s, R[i], kn, rule)[0]
                keys = [(i, k) for i in Q for k in range(len(Q[i]["samples"]))]
                for kk in range(7):
                    pa = [np.mean([st[(i, k, rule)][min(kk, Q[i]["samples"][k]["n_search"])] for i, k in keys]) for rule in ("alias", "support")]
                    out.append(f"| {m} | {c} | {kk} | {pa[0]:.3f} | {pa[1]:.3f} | {np.mean([Q[i]['samples'][k]['n_search'] == kk for i, k in keys]):.3f} | "
                               f"{np.mean([Q[i]['samples'][k]['n_search'] > kk for i, k in keys]):.3f} |")
        out += ["", "## Table C3 (E008 Table B, primary subset, pooled over hop counts: Spearman(n_search, need_strict) and Spearman(n_search, n_hops), all 7 models)", "",
                "| model | prompt | n q | mean searches | Spearman(n_search, need_strict) | Spearman(n_search, n_hops) | strict acc % |", "|---|---|---|---|---|---|---|"]
        for l in T8:
            if "| fully retrievable (alias) | all | 628 |" in l:
                f = [x.strip() for x in l.strip("|").split("|")]
                out.append(f"| {f[0]} | {f[1]} | {f[4]} | {f[5]} | {f[7]} | {f[8]} | {f[9]} |")
        out.append("")
    open(os.path.join(base, "e009_tables.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
