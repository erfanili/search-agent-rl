#!/usr/bin/env python
"""E008 Part C counterfactual sufficiency: one model under P2, MuSiQue only, the first episode (sample 0) per question.

  CUDA_VISIBLE_DEVICES=4 .venv-verl/bin/python scripts/exp/E008_cf.py --model qwen3b-instruct

Input: $DATA_ROOT/logs/E008/rollouts/<model>/P2/samples.jsonl (run with --save-contexts: sample 0 keeps response_ids).
Decision points: the start of every turn of that episode whose action is a search or the answer (invalid turns are
not decision points). A turn starts at the first model segment after an <information> / invalid-message env block
(or at the response start); a forced turn's segments (think, env forced tag, content) belong to one turn.
Decision index d = 1 + number of searches executed before the point (d = 1: before the first search or a direct
answer). Actual decision: stop = the turn answers, continue = it searches.
At each point: force an answer from the context so far (prompt + response up to the point), 5 samples:
run_episode on that context with depth_policy "exact:0" (the environment writes <answer> as in the rollout's forced
turns; the policy may reason first), max_turns 1, response_length = 4,096 - tokens already used, per turn
max_tokens min(512, 8192 - context), T 0.7, top_p 1.0, md5 seed of (id, "cf", d, k), prefix caching off.
sufficient = >= 3/5 correct (strict rule alias_match_strict, primary; the E001 rule is stored too).
Output: $DATA_ROOT/logs/E008/partC/<model>/{points.jsonl, run.json}
"""
import argparse, asyncio, hashlib, json, os, subprocess, sys, time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent.paths import DATA  # noqa: E402
from agent.qa_metrics import cover_match, strip_environment_text  # noqa: E402
from agent.reward import alias_match_strict  # noqa: E402
from agent.search_r1_rollout import RolloutConfig, run_episode  # noqa: E402
from E002_run import BatchRetriever, parse  # noqa: E402
from E008_prompts import make_prompt  # noqa: E402
from E008_rollout import MAX_MODEL_LEN, model_path  # noqa: E402

N = 5


def decision_points(segments):
    """-> [(offset, action)] with action in {"search", "answer"}; offset in response tokens."""
    turns, cur, off, start = [], [], 0, 0
    for role, kind, n in segments:
        if role == "env" and kind in ("information", "invalid_msg"):
            if cur:
                turns.append((start, cur))
            cur = []
            off += n
            start = off
            continue
        cur.append((role, kind))
        off += n
    if cur:
        turns.append((start, cur))
    out = []
    for s, segs in turns:
        kinds = {k for r, k in segs if r == "model"}
        act = "answer" if "answer" in kinds else "search" if "search" in kinds else None
        if act:
            out.append((s, act))
    return out


async def main_async(a):
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    src = os.path.join(DATA, "logs", "E008", "rollouts", a.model, "P2", "samples.jsonl")
    Q = [json.loads(l) for l in open(src)]
    Q = [q for q in Q if q["source"] == "musique"]
    assert all("response_ids" in q["samples"][0] for q in Q), "rollout was not run with --save-contexts"
    out = os.path.join(DATA, "logs", "E008", "partC", a.model)
    os.makedirs(out, exist_ok=True)
    path, kind = model_path(a.model)
    t0 = time.time()
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(model=path, dtype="bfloat16", seed=0, max_model_len=MAX_MODEL_LEN,
                                                             gpu_memory_utilization=0.85, enable_prefix_caching=False))
    tok = await engine.get_tokenizer()
    retriever = BatchRetriever(topk=3)  # never called (exact:0 forces the answer)
    sem = asyncio.Semaphore(a.concurrency)
    counter = [0]

    async def forced(q, d, k, ctx, budget):
        turn = [0]

        async def generate(context_ids, stop):
            counter[0] += 1
            seed = int(hashlib.md5(f"{q['id']}|cf|{d}|{k}|{turn[0]}".encode()).hexdigest()[:8], 16)
            turn[0] += 1
            sp = SamplingParams(temperature=0.7, top_p=1.0, seed=seed, stop=list(stop), include_stop_str_in_output=True,
                                max_tokens=max(1, min(512, MAX_MODEL_LEN - len(context_ids))))
            final = None
            async for o in engine.generate({"prompt_token_ids": list(context_ids)}, sp, request_id=f"cf-{counter[0]}"):
                final = o
            return list(final.outputs[0].token_ids)

        cfg = RolloutConfig(max_turns=1, topk=3, max_obs_tokens=500, response_length=max(1, budget), invalid_action="retry",
                            depth_policy="exact:0")
        async with sem:
            ep = await run_episode(ctx, generate, retriever, tok, cfg)
        text = tok.decode(ep.response_ids, skip_special_tokens=True)
        ans, status = parse(strip_environment_text(text))
        return {"text": text, "answer": ans, "parse": status, "finish": ep.finish,
                "strict": int(alias_match_strict(text, q["answers"])),
                "correct": int(ans is not None and cover_match(ans, q["answers"]) == 1.0)}

    async def question(q):
        s0 = q["samples"][0]
        pids = tok.encode(make_prompt("P2", kind, tok, q["question"]), add_special_tokens=False)
        rid = s0["response_ids"]
        pts = decision_points(s0["segments"])
        rows = []
        n_done = 0
        for off, act in pts:
            d = 1 + n_done
            ctx = pids + rid[:off]
            S = await asyncio.gather(*[forced(q, d, k, ctx, 4096 - off) for k in range(N)])
            rows.append({"id": q["id"], "n_hops": q["n_hops"], "d": d, "offset": off, "action": act,
                         "stop": int(act == "answer"), "n_strict": sum(x["strict"] for x in S),
                         "n_correct": sum(x["correct"] for x in S), "sufficient": int(sum(x["strict"] for x in S) >= 3),
                         "sufficient_e001": int(sum(x["correct"] for x in S) >= 3), "samples": S})
            n_done += act == "search"
        return rows

    R = await asyncio.gather(*[question(q) for q in Q])
    with open(f"{out}/points.jsonl", "w") as f:
        for rows in R:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    git = lambda *c: subprocess.run(["git", "-C", ROOT, *c], capture_output=True, text=True).stdout.strip()
    meta = {"model": a.model, "model_path": path, "source": src, "n_questions": len(Q), "n_points": sum(len(r) for r in R),
            "n_samples": N, "prefix_caching": False, "wall_s": round(time.time() - t0, 1), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty_files": len(git("status", "--porcelain").splitlines())}
    json.dump(meta, open(f"{out}/run.json", "w"), indent=2)
    print(json.dumps(meta), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--concurrency", type=int, default=1024)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
