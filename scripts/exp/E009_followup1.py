#!/usr/bin/env python
"""E009 follow-up 1 tables (no generation).

  .venv-verl/bin/python scripts/exp/E009_followup1.py > $DATA_ROOT/logs/E009/followup1/followup1_tables.md

1. S4 / Table B2 robustness, non-forced points (as E009_tables.py: same probe, AUROC, regression, bootstrap):
   pos "tag"  = current S4 (hidden.npz: right before the token holding the tag's "<").
   pos "info" = hidden_info.npz (E009_hidden_info.py: last token of the preceding </information>; d = 1: last prompt token).
   transfer   = qwen3b-instruct's fixed-layer (L24) probe, fit on all qwen3b-instruct non-forced points at that
                position (StandardScaler + LogisticRegressionCV, C chosen by 5-fold StratifiedGroupKFold by question),
                applied unchanged (its own scaler) to E006-S-s0's L24 states at the same position; score = logit.
                The two models share the 628 questions; labels are each model's own.
   B2 = logistic regression of stop on [d, sufficient, z-scored S4 logit], z over the model's points.
2. Table A2 at k = n_hops under strict, E001 (cover_match on the parsed answer) and token-F1 (agent.qa_metrics.token_f1
   on the parsed answer, 0 when no answer is parsed; gold = row "answers"), per-question means of 5 samples, paired.
"""
import os, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E009_common import E, ids, rows_by_id  # noqa: E402
from E009_tables import FIXED, acell, afmt, load, probe_oof, pse  # noqa: E402
from E002_tables import auroc  # noqa: E402
from agent.qa_metrics import token_f1  # noqa: E402

MODELS = ["qwen3b-instruct", "E006-S-s0", "qwen7b-instruct"]
CONDS = ["OWN", "GOLDQ", "GOLDDOC"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def b2(dd, y, score, stop, g):
    from sklearn.linear_model import LogisticRegression
    z = (score - score.mean()) / score.std()
    X = np.column_stack([dd, y, z])
    fit = lambda X_, y_: LogisticRegression(penalty=None, max_iter=2000).fit(X_, y_)
    f0 = fit(X, stop)
    idx = defaultdict(list)
    for k, q in enumerate(g):
        idx[q].append(k)
    uq, rng, bs = np.unique(g), np.random.default_rng(0), []
    for _ in range(1000):
        sel = np.concatenate([idx[q] for q in rng.choice(uq, len(uq))])
        if len(set(stop[sel])) < 2:
            continue
        f = fit(X[sel], stop[sel])
        bs.append(np.r_[f.intercept_, f.coef_[0]])
    bs, co = np.array(bs), np.r_[f0.intercept_, f0.coef_[0]]
    return [f"{co[j]:.3f} [{np.percentile(bs[:, j], 2.5):.3f}, {np.percentile(bs[:, j], 97.5):.3f}]" for j in range(4)]


def fit_full(X, y, g):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g))
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-4, 2, 7), cv=cv, scoring="roc_auc",
                                                                penalty="l2", max_iter=5000, n_jobs=8)).fit(X, y)


def main():
    out = ["# E009 follow-up 1", ""]
    D = {}
    for m in MODELS:
        d0 = os.path.join(E, "partB", m)
        P = load(os.path.join(d0, "points.jsonl"))
        keep = np.array([not x["forced"] for x in P])
        P = [x for x, k in zip(P, keep) if k]
        D[m] = dict(y=np.array([x["sufficient"] for x in P]), g=np.array([x["id"] for x in P]),
                    dd=np.array([x["d"] for x in P]), stop=np.array([x["stop"] for x in P], float))
        for pos, f in (("tag", "hidden.npz"), ("info", "hidden_info.npz")):
            Z = np.load(os.path.join(d0, f))
            D[m][pos] = (list(Z["layers"]), Z["H"][keep])
    rows_a, rows_b, rows_l = [], [], []
    strata = lambda dd: [("all", dd > 0), ("d = 1", dd == 1), ("d = 2", dd == 2), ("d = 3+", dd >= 3)]
    for m in MODELS:
        x = D[m]
        y, g, dd, stop = x["y"], x["g"], x["dd"], x["stop"]
        variants = []
        for pos in ("tag", "info"):
            layers, H = x[pos]
            oof = {l: probe_oof(H[:, j], y, g) for j, l in enumerate(layers)}
            la = {l: auroc(p[y == 1], p[y == 0]) for l, p in oof.items()}
            fx, best = FIXED[max(layers)], max(la, key=la.get)
            rows_l.append(f"| {m} | {pos} | " + ", ".join(f"L{l} {la[l]:.3f}" for l in layers) + " |")
            variants.append((pos, f"own probe, best L{best}", oof[best], None))
            variants.append((pos, f"own probe, fixed L{fx}", oof[fx], logit(oof[fx])))
            if m == "E006-S-s0":
                s = D["qwen3b-instruct"]
                ls3, H3 = s[pos]
                j3 = ls3.index(24)
                pipe = fit_full(H3[:, j3], s["y"], s["g"])
                sc = pipe.decision_function(H[:, layers.index(24)])
                variants.append((pos, "qwen3b-instruct L24 probe (transfer)", sc, sc))
        for pos, name, sc, lg in variants:
            rows_a.append(f"| {m} | {pos} | {name} | " + " | ".join(afmt(acell(sc, y, msk)) for _, msk in strata(dd)) + " |")
            if lg is not None:
                rows_b.append(f"| {m} | {pos} | {name} | {len(y)} | " + " | ".join(b2(dd, y, lg, stop, g)) + " |")
    out += ["## 1a. S4 AUROC for sufficient (non-forced points; [95% CI] (n sufficient / n insufficient); † < 30 sufficient)",
            "pos: tag = current (right before the tag's \"<\"); info = last token of the preceding </information> (d = 1: last prompt token).", "",
            "| model | pos | probe | all | d = 1 | d = 2 | d = 3+ |", "|---|---|---|---|---|---|---|"] + rows_a + ["",
            "S4 out-of-fold AUROC by layer (overall):", "", "| model | pos | AUROC by layer |", "|---|---|---|"] + rows_l + ["",
            "## 1b. Table B2 variants (logistic regression of stop on [d, sufficient, S4 score (z)]; 95% CI over 1,000 question bootstraps)", "",
            "| model | pos | probe | n points | intercept | d (per step) | sufficient | S4 score (per SD) |",
            "|---|---|---|---|---|---|---|---|"] + rows_b + [""]

    # 2. lenient A2
    R = rows_by_id()
    idsA = ids("partA", False)
    out += ["## 2. Table A2 under strict, E001 and token-F1 (k = n_hops; % or F1 × 100; paired per question; mean ± SE over questions)", "",
            "| model | metric | hops | n q | OWN | GOLDQ | GOLDDOC | GOLDDOC − GOLDQ | GOLDQ − OWN | 100 − GOLDDOC |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        A = {(x["id"], x["cond"], x["k"]): x for x in load(os.path.join(E, "partA", m, "samples.jsonl"))}
        for met in ("strict", "E001", "token-F1"):
            def val(i, c):
                x = A.get((i, c, R[i]["n_hops"]))
                if x is None:
                    return None
                if met == "strict":
                    return np.mean([s["strict"] for s in x["samples"]])
                if met == "E001":
                    return np.mean([s["correct"] for s in x["samples"]])
                return np.mean([token_f1(s["answer"], R[i]["answers"]) if s["answer"] is not None else 0.0 for s in x["samples"]])
            for h in (2, 3, 4, "all"):
                Q = [i for i in idsA if (h == "all" or R[i]["n_hops"] == h) and all(val(i, c) is not None for c in CONDS)]
                o, gq, gd = ([val(i, c) for i in Q] for c in CONDS)
                out.append(f"| {m} | {met} | {h} | {len(Q)} | {pse(o)} | {pse(gq)} | {pse(gd)} | {pse([b - a for a, b in zip(gq, gd)])} | "
                           f"{pse([b - a for a, b in zip(o, gq)])} | {pse([1 - b for b in gd])} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
