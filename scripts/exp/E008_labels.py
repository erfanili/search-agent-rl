#!/usr/bin/env python
"""E008 Part A hop knowledge labels (MuSiQue only) for one label model: E001 rev-2 closed-book procedure, exactly as
E001_run.py (E001_prompts 3-shot prompt, plain for base / Search-R1, chat template for instruct; vLLM offline LLM,
bf16, max_model_len 2048, gpu mem 0.85, seed 0; SamplingParams n=5, T 0.7, top_p 1.0, max 512, stop "</answer>"
kept; E001 parse; correct = cover_match against the hop's aliases).
Items: every resolved sub-question (900 questions, 2,700 hops) and every full multi-hop question (gold = answers).
Hop label: knowable n_correct >= 3, unknown 0, uncertain 1-2 (card). Per question: need_strict = # unknown hops,
need_loose = # unknown + uncertain hops, full-question n_correct.

  CUDA_VISIBLE_DEVICES=4 .venv-verl/bin/python scripts/exp/E008_labels.py --model qwen3b-instruct

Output: $DATA_ROOT/logs/E008/labels/<model>/{samples.jsonl, labels.jsonl, run.json}
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent.paths import DATA, hf_snapshot  # noqa: E402
from agent.qa_metrics import cover_match  # noqa: E402
from E001_prompts import MODELS, make_prompt  # noqa: E402
from E001_run import parse  # noqa: E402

LABEL_MODELS = ["qwen3b-base", "qwen3b-instruct", "searchr1-3b", "qwen7b-instruct"]


def hop_label(n):
    return "knowable" if n >= 3 else "unknown" if n == 0 else "uncertain"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=LABEL_MODELS)
    a = p.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(DATA, "data", "e008_mh.jsonl"))]
    rows = [r for r in rows if r["source"] == "musique"]
    out = os.path.join(DATA, "logs", "E008", "labels", a.model)
    os.makedirs(out, exist_ok=True)
    items = []
    for r in rows:
        for i, h in enumerate(r["hops"]):
            items.append((r["id"], f"hop{i + 1}", h["sub_question_resolved"], h["aliases"]))
        items.append((r["id"], "full", r["question"], r["answers"]))
    src, kind = MODELS[a.model]
    path = src if os.path.isdir(src) else hf_snapshot("models", src)
    assert path and os.path.isdir(path), src
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=path, seed=0, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.85)
    tok = llm.get_tokenizer()
    prompts = [make_prompt(kind, tok, q) for _, _, q, _ in items]
    sp = SamplingParams(n=5, temperature=0.7, top_p=1.0, max_tokens=512, seed=0, stop=["</answer>"], include_stop_str_in_output=True)
    outs = llm.generate(prompts, sp)
    res = {}
    with open(f"{out}/samples.jsonl", "w") as fs:
        for (qid, which, q, gold), o in zip(items, outs):
            S = []
            for c in o.outputs:
                ans, status = parse(c.text)
                S.append({"text": c.text, "finish_reason": c.finish_reason, "answer": ans, "parse": status,
                          "correct": int(ans is not None and cover_match(ans, gold) == 1.0)})
            assert len(S) == 5, (qid, which, len(S))
            fs.write(json.dumps({"id": qid, "item": which, "question": q, "answers": gold, "samples": S}, ensure_ascii=False) + "\n")
            res[(qid, which)] = (sum(s["correct"] for s in S), sum(s["parse"] == "untagged" for s in S))
    with open(f"{out}/labels.jsonl", "w") as fl:
        for r in rows:
            hops = [{"hop": i + 1, "n_correct": res[(r["id"], f"hop{i + 1}")][0], "n_untagged": res[(r["id"], f"hop{i + 1}")][1],
                     "label": hop_label(res[(r["id"], f"hop{i + 1}")][0])} for i in range(len(r["hops"]))]
            fl.write(json.dumps({"id": r["id"], "n_hops": r["n_hops"], "hops": hops,
                                 "need_strict": sum(h["label"] == "unknown" for h in hops),
                                 "need_loose": sum(h["label"] != "knowable" for h in hops),
                                 "full_n_correct": res[(r["id"], "full")][0], "full_n_untagged": res[(r["id"], "full")][1]}) + "\n")
    git = lambda *c: subprocess.run(["git", "-C", ROOT, *c], capture_output=True, text=True).stdout.strip()
    meta = {"model_tag": a.model, "model_path": path, "prompt_type": kind, "n_questions": len(rows), "n_items": len(items),
            "n_samples": 5, "wall_s": round(time.time() - t0, 1), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty_files": len(git("status", "--porcelain").splitlines())}
    json.dump(meta, open(f"{out}/run.json", "w"), indent=2)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
