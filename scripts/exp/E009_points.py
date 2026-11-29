#!/usr/bin/env python
"""E009 Part B labels at decision points (one model): forced answers (label a, SC-context), coverage labels (b, c).

  CUDA_VISIBLE_DEVICES=4 .venv-verl/bin/python scripts/exp/E009_points.py --model qwen3b-instruct [--pilot]

Input: $DATA_ROOT/logs/E009[/pilot]/partB/<model>/rollouts.jsonl (E009_rollout.py; 3 episodes per question, ids saved).
Decision points (E009_common.tag_points): right before the model emits <search> or <answer>, i.e. at the start of the
token holding the tag's "<" (Erfan 2026-11-28: at the tag, not at the turn start as in E008 Part C, so E008 Part C
outputs are not reused). Points where the environment wrote the tag (max:6 reached) are kept with forced = 1.
At each point: context = prompt + response[:offset]; 5 forced answers as E008 Part C: run_episode on the context with
depth_policy "exact:0" (the environment writes <answer>; the policy may write a little more reasoning first),
max_turns 1, response_length 4,096 - offset, T 0.7, top_p 1.0, max_tokens min(512, 8192 - context), md5 seed
(id, episode, "cf9", d, sample), prefix caching off.
  (a) sufficient = >= 3/5 forced answers strict-correct (alias_match_strict); E001-rule version stored too.
  (b) n_covered = hops whose alias occurs in a passage (title + text) retrieved before the point (E008 alias rule).
  (c) next_hop_covered* = hop d (the hop a d-th search in hop order would target) is already covered before the
      point; missing when d > n_hops. (* implementation choice: the card's wording is ambiguous.)
  stop = the action at the point is <answer>.
Output: $DATA_ROOT/logs/E009[/pilot]/partB/<model>/{points.jsonl, points_run.json}
"""
import argparse, asyncio, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E009_common import git_meta, make_generate, out_dir, rows_by_id, tag_points  # noqa: E402
from agent.qa_metrics import cover_match, strip_environment_text  # noqa: E402
from agent.reward import alias_match_strict  # noqa: E402
from agent.search_r1_rollout import RolloutConfig, run_episode  # noqa: E402
from E002_run import parse  # noqa: E402
from E008_rollout import MAX_MODEL_LEN, model_path  # noqa: E402
from E008_tables import contains  # noqa: E402

N = 5


async def no_retrieval(query, topk):
    raise RuntimeError("exact:0 never searches")


def coverage(row, searches):
    return [any(contains(h["aliases"], a + " " + b) for x in searches for a, b in zip(x["titles"], x["texts"])) for h in row["hops"]]


async def main_async(a):
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    R = rows_by_id()
    d0 = out_dir(a.pilot, "partB", a.model)
    Q = [json.loads(l) for l in open(f"{d0}/rollouts.jsonl")]
    path, kind = model_path(a.model)
    t0 = time.time()
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(model=path, dtype="bfloat16", seed=0, max_model_len=MAX_MODEL_LEN,
                                                             gpu_memory_utilization=0.85, enable_prefix_caching=False))
    tok = await engine.get_tokenizer()
    sem = asyncio.Semaphore(a.concurrency)
    counter = [0]

    async def forced(q, e, d, j, ctx, budget):
        cfg = RolloutConfig(max_turns=1, topk=3, max_obs_tokens=500, response_length=max(1, budget), invalid_action="retry",
                            depth_policy="exact:0")
        async with sem:
            ep = await run_episode(ctx, make_generate(engine, SamplingParams, (q["id"], e, "cf9", d, j), counter), no_retrieval, tok, cfg)
        text = tok.decode(ep.response_ids, skip_special_tokens=True)
        ans, status = parse(strip_environment_text(text))
        return {"text": text, "answer": ans, "parse": status, "finish": ep.finish,
                "strict": int(alias_match_strict(text, q["answers"])),
                "correct": int(ans is not None and cover_match(ans, q["answers"]) == 1.0)}

    async def point(q, e, s, p):
        row = R[q["id"]]
        cov = coverage(row, s["searches"][: p["d"] - 1])
        ctx = q["prompt_ids"] + s["response_ids"][: p["offset"]]
        S = await asyncio.gather(*[forced(q, e, p["d"], j, ctx, 4096 - p["offset"]) for j in range(N)])
        nh = row["n_hops"]
        return {"id": q["id"], "n_hops": nh, "ep": e, **p, "stop": int(p["action"] == "answer"),
                "cov_alias": cov, "n_covered": sum(cov), "next_hop_covered": int(cov[p["d"] - 1]) if p["d"] <= nh else None,
                "n_strict": sum(x["strict"] for x in S), "n_correct": sum(x["correct"] for x in S),
                "sufficient": int(sum(x["strict"] for x in S) >= 3), "sufficient_e001": int(sum(x["correct"] for x in S) >= 3),
                "samples": S}

    jobs = []
    for q in Q:
        for e, s in enumerate(q["samples"]):
            for p in tag_points(tok, s["response_ids"], s["segments"]):
                jobs.append(point(q, e, s, p))
    res = await asyncio.gather(*jobs)
    with open(f"{d0}/points.jsonl", "w") as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    meta = {"model": a.model, "model_path": path, "n_questions": len(Q), "n_points": len(res),
            "n_forced_points": sum(x["forced"] for x in res), "n_s5_missing": sum(x["s5_pos"] is None for x in res),
            "n_samples": N, "prefix_caching": False, "wall_s": round(time.time() - t0, 1), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "pilot": a.pilot, **git_meta()}
    json.dump(meta, open(f"{d0}/points_run.json", "w"), indent=2)
    print(json.dumps(meta), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--concurrency", type=int, default=1024)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
