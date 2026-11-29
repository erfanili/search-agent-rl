#!/usr/bin/env python
"""E011 Part C.1: E004 pool relabelled with Qwen2.5-7B-Instruct, MIX-50-7B, 7B sc_agreement, training parquets.

  CUDA_VISIBLE_DEVICES=4 .venv-verl/bin/python scripts/exp/E011_partC_data.py label
  .venv-verl/bin/python scripts/exp/E011_partC_data.py mix
  CUDA_VISIBLE_DEVICES=4 .venv-verl/bin/python scripts/exp/E011_partC_data.py sc
  .venv-verl/bin/python scripts/exp/E011_partC_data.py data

label  = E004_build_data.py label (E001 revision-2 procedure: E001 3-shot closed-book prompt in the chat template,
         n 5, T 0.7, top_p 1.0, max 512 tokens, stop "</answer>", vLLM seed 0, E001 parse, cover match; knowable
         n_correct >= 3, unknowable 0, uncertain 1-2; clarification class) on the same 8,000-question E004 pool
         ($DATA_ROOT/verl_data/e004/pool.jsonl), model Qwen2.5-7B-Instruct.
mix    = E004_build_data.py mix for MIX-50 only (knowable / unknowable without clarification; per source equal
         knowable and unknowable counts, PopQA up to 800 + 800, TriviaQA fills up to 3,200 in total; default_rng(0);
         shuffled), from the 7B labels.
sc     = E005_sc.py gen (E001 closed-book prompt, n 5, T 0.7, top_p 1.0, max 512, stop "</answer>", seed 1 for the
         engine and SamplingParams; agreement = E003_tables.agreement) with Qwen2.5-7B-Instruct on MIX-50-7B.
data   verl parquets as E004 mix / E005 data (agent search_r1_agent, ground truth = answers, extra_info {index, id,
         question, split, e004_label (the 7B label), source, sc_agreement}) under three prompts: P2 (E002
         plain_prompt, the training prompt), P6 (E002) and P2-MH (E008), one user message each; val = first 64 rows.
Outputs: $DATA_ROOT/verl_data/e011/{pool_labels_7b.jsonl, pool_samples_7b.jsonl, label_run_7b.json,
         e011_train_mix50_7b.jsonl, mix_meta_7b.json, sc_samples_7b.jsonl, sc_agreement_7b.jsonl, sc_run_7b.json,
         sc_report_7b.md, mix50sc7b_P2/, mix50sc7b_P6/, mix50sc7b_P2-MH/}
"""
import json, os, subprocess, sys, time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent.paths import DATA, hf_snapshot  # noqa: E402
from E004_build_data import AGENT_NAME, TARGET, sha  # noqa: E402
from E005_sc import agreement  # noqa: E402

POOL = os.path.join(DATA, "verl_data", "e004", "pool.jsonl")
OUT = os.path.join(DATA, "verl_data", "e011")
MODEL = "Qwen/Qwen2.5-7B-Instruct"


def git_meta():
    git = lambda *c: subprocess.run(["git", "-C", ROOT, *c], capture_output=True, text=True).stdout.strip()
    return {"git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty_files": len(git("status", "--porcelain").splitlines())}


def label():
    from vllm import LLM, SamplingParams
    from agent.qa_metrics import cover_match
    from E001_prompts import make_prompt
    from E001_run import label as lab, parse
    from E001_tables import uclass
    os.makedirs(OUT, exist_ok=True)
    rows = [json.loads(l) for l in open(POOL)]
    path = hf_snapshot("models", MODEL)
    t0 = time.time()
    llm = LLM(model=path, seed=0, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85)
    tok = llm.get_tokenizer()
    outs = llm.generate([make_prompt("chat", tok, r["question"]) for r in rows],
                        SamplingParams(n=5, temperature=0.7, top_p=1.0, max_tokens=512, seed=0, stop=["</answer>"],
                                       include_stop_str_in_output=True))
    with open(f"{OUT}/pool_samples_7b.jsonl", "w") as fs, open(f"{OUT}/pool_labels_7b.jsonl", "w") as fl:
        for r, o in zip(rows, outs):
            S = []
            for c in o.outputs:
                ans, st = parse(c.text)
                s = {"text": c.text, "answer": ans, "parse": st, "correct": int(ans is not None and cover_match(ans, r["answers"]) == 1.0)}
                s["untagged_class"] = uclass(s)
                S.append(s)
            n = sum(s["correct"] for s in S)
            fs.write(json.dumps({"id": r["id"], "samples": S}) + "\n")
            fl.write(json.dumps({"id": r["id"], "source": r["source"], "n_correct": n, "label": lab(n),
                                 "clarification": any(s["untagged_class"] == "clarification" for s in S)}) + "\n")
    json.dump({"model_path": path, "n": len(rows), "wall_s": round(time.time() - t0, 1), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
               **git_meta()}, open(f"{OUT}/label_run_7b.json", "w"), indent=2)


def mix():
    rows = {r["id"]: r for r in map(json.loads, open(POOL))}
    labs = [json.loads(l) for l in open(f"{OUT}/pool_labels_7b.jsonl")]
    keep = [l for l in labs if l["label"] in ("knowable", "unknowable") and not l["clarification"]]
    by = {(s, L): sorted(l["id"] for l in keep if l["source"] == s and l["label"] == L)
          for s in ("popqa", "triviaqa") for L in ("knowable", "unknowable")}
    half = TARGET // 2
    cap = {s: min(len(by[(s, "knowable")]), len(by[(s, "unknowable")])) for s in ("popqa", "triviaqa")}
    n_pq = min(cap["popqa"], half // 2)
    n_tq = min(cap["triviaqa"], half - n_pq)
    n_pq = min(cap["popqa"], half - n_tq)
    size = {"popqa": 2 * n_pq, "triviaqa": 2 * n_tq}
    rng = np.random.default_rng(0)
    sel = []
    for s in ("popqa", "triviaqa"):
        nk = round(0.5 * size[s])
        nu = size[s] - nk
        sel += [(i, "knowable") for i in rng.choice(by[(s, "knowable")], nk, replace=False)]
        sel += [(i, "unknowable") for i in rng.choice(by[(s, "unknowable")], nu, replace=False)]
    sel = [sel[k] for k in rng.permutation(len(sel))]
    jl = f"{OUT}/e011_train_mix50_7b.jsonl"
    with open(jl, "w") as f:
        for i, L in sel:
            f.write(json.dumps({**rows[i], "label": L}) + "\n")
    lab3 = {l["id"]: l for l in map(json.loads, open(os.path.join(DATA, "verl_data", "e004", "pool_labels.jsonl")))}
    lab7 = {l["id"]: l for l in labs}
    agree = {f"3B {a} -> 7B {b}": sum(lab3[i]["label"] == a and lab7[i]["label"] == b for i in lab7)
             for a in ("knowable", "uncertain", "unknowable") for b in ("knowable", "uncertain", "unknowable")}
    meta = {"pool_counts": {f"{s}/{L}": len(v) for (s, L), v in by.items()},
            "labels_7b": {L: sum(l["label"] == L for l in labs) for L in ("knowable", "uncertain", "unknowable")},
            "dropped": {"uncertain": sum(l["label"] == "uncertain" for l in labs),
                        "clarification_knowable_or_unknowable": sum(l["clarification"] and l["label"] != "uncertain" for l in labs)},
            "size_per_source": size, "n": len(sel),
            "counts": {f"{s}/{L}": sum(rows[i]["source"] == s and l == L for i, l in sel) for s in ("popqa", "triviaqa") for L in ("knowable", "unknowable")},
            "label_transition_3b_to_7b": agree, "jsonl": jl, "sha256": sha(jl)}
    json.dump(meta, open(f"{OUT}/mix_meta_7b.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


def sc():
    from vllm import LLM, SamplingParams
    from E001_prompts import make_prompt
    from E001_run import parse
    rows = [json.loads(l) for l in open(f"{OUT}/e011_train_mix50_7b.jsonl")]
    path = hf_snapshot("models", MODEL)
    t0 = time.time()
    llm = LLM(model=path, seed=1, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85)
    tok = llm.get_tokenizer()
    outs = llm.generate([make_prompt("chat", tok, r["question"]) for r in rows],
                        SamplingParams(n=5, temperature=0.7, top_p=1.0, max_tokens=512, seed=1, stop=["</answer>"], include_stop_str_in_output=True))
    with open(f"{OUT}/sc_samples_7b.jsonl", "w") as fs, open(f"{OUT}/sc_agreement_7b.jsonl", "w") as fa:
        for r, o in zip(rows, outs):
            S = []
            for c in o.outputs:
                ans, st = parse(c.text)
                S.append({"text": c.text, "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids), "answer": ans, "parse": st})
            fs.write(json.dumps({"id": r["id"], "question": r["question"], "label": r["label"], "samples": S}) + "\n")
            fa.write(json.dumps({"id": r["id"], "label": r["label"], "sc_agreement": agreement(S),
                                 "n_untagged": sum(s["parse"] == "untagged" for s in S)}) + "\n")
    json.dump({"model_path": path, "n_questions": len(rows), "n_samples": 5, "seed": 1, "wall_s": round(time.time() - t0, 1),
               "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), **git_meta()}, open(f"{OUT}/sc_run_7b.json", "w"), indent=2)


def data():
    import pandas as pd
    from E002_prompts import plain_prompt as p2
    from E008_prompts import plain_prompt as p8
    from E002_tables import auroc, auroc_ci
    rows = [json.loads(l) for l in open(f"{OUT}/e011_train_mix50_7b.jsonl")]
    A = {r["id"]: r for r in map(json.loads, open(f"{OUT}/sc_agreement_7b.jsonl"))}
    for cond, fn in (("P2", p2), ("P6", p2), ("P2-MH", p8)):
        vr = [{"data_source": r["source"], "agent_name": AGENT_NAME, "prompt": [{"role": "user", "content": fn(cond, r["question"])}],
               "ability": "fact-reasoning", "reward_model": {"style": "rule", "ground_truth": {"target": [str(a) for a in r["answers"]]}},
               "extra_info": {"index": k, "id": r["id"], "question": r["question"], "split": "train", "e004_label": r["label"],
                              "source": r["source"], "sc_agreement": float(A[r["id"]]["sc_agreement"])}} for k, r in enumerate(rows)]
        d = f"{OUT}/mix50sc7b_{cond}"
        os.makedirs(d, exist_ok=True)
        pd.DataFrame(vr).to_parquet(f"{d}/train.parquet")
        pd.DataFrame(vr[:64]).to_parquet(f"{d}/val.parquet")
    y = np.array([r["label"] == "unknowable" for r in rows], dtype=int)
    a = np.array([A[r["id"]]["sc_agreement"] for r in rows])
    au, ci = auroc((1 - a)[y == 1], (1 - a)[y == 0]), auroc_ci((1 - a)[y == 1], (1 - a)[y == 0])
    L = [f"# E011 7B self-consistency targets (MIX-50-7B, n = {len(rows)})", "",
         f"AUROC of (1 - a), unknowable vs knowable: {au:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] (n knowable {int((y == 0).sum())}, unknowable {int(y.sum())})", "",
         "| a | knowable n | knowable share | unknowable n | unknowable share |", "|---|---|---|---|---|"]
    for v in (0.2, 0.4, 0.6, 0.8, 1.0):
        k = int((np.isclose(a, v) & (y == 0)).sum()); u = int((np.isclose(a, v) & (y == 1)).sum())
        L.append(f"| {v:.1f} | {k} | {k / max(1, (y == 0).sum()):.3f} | {u} | {u / max(1, y.sum()):.3f} |")
    L += ["", f"mean a: knowable {a[y == 0].mean():.3f}, unknowable {a[y == 1].mean():.3f}; untagged samples: "
              f"{sum(r['n_untagged'] for r in A.values())} of {5 * len(A)}"]
    open(f"{OUT}/sc_report_7b.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"label": label, "mix": mix, "sc": sc, "data": data}[sys.argv[1]]()
