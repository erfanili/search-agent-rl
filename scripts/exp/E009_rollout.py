#!/usr/bin/env python
"""E009 Part B source rollouts: the E008 P2 rollout rerun on the 628 primary MuSiQue questions, 3 episodes per question,
with the response token ids of every episode saved (Erfan 2026-11-28: E008 kept ids for episode 1 only, and the other
episodes cannot be rebuilt exactly from text, so the P2 rollouts are rerun with ids saved).

  CUDA_VISIBLE_DEVICES=4 .venv-verl/bin/python scripts/exp/E009_rollout.py --model qwen3b-instruct [--pilot]

Settings as E008_rollout.py, P2: RolloutConfig(max_turns=6, topk=3, max_obs_tokens=500, response_length=4096,
invalid_action="retry", depth_policy="max:6"), T 0.7, top_p 1.0, max_tokens min(512, 8192 - context), md5 seed per
(id, sample, turn) (the E008 formula), vLLM bf16, prefix caching off, closed corpus top-3 (localhost:8001).
Output: $DATA_ROOT/logs/E009[/pilot]/partB/<model>/{rollouts.jsonl, rollout_run.json}; per episode the E008 fields
plus prompt_ids and response_ids.
"""
import argparse, asyncio, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E009_common import MAX_MODEL_LEN, URL, git_meta, ids, make_generate, out_dir, rows_by_id  # noqa: E402
from agent.qa_metrics import cover_match, strip_environment_text  # noqa: E402
from agent.reward import alias_match_strict  # noqa: E402
from agent.search_r1_rollout import RolloutConfig, run_episode  # noqa: E402
from E002_run import parse  # noqa: E402
from E008_prompts import make_prompt  # noqa: E402
from E008_rollout import UrlRetriever, hit_fields, model_path  # noqa: E402

N = 3


async def main_async(a):
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    R = rows_by_id()
    rows = [R[i] for i in (ids("partA", True) if a.pilot else ids("partB"))]
    out = out_dir(a.pilot, "partB", a.model)
    path, kind = model_path(a.model)
    t0 = time.time()
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(model=path, dtype="bfloat16", seed=0, max_model_len=MAX_MODEL_LEN,
                                                             gpu_memory_utilization=0.85, enable_prefix_caching=False))
    tok = await engine.get_tokenizer()
    cfg = RolloutConfig(max_turns=6, topk=3, max_obs_tokens=500, response_length=4096, invalid_action="retry", depth_policy="max:6")
    retriever = UrlRetriever(URL, topk=3)
    sem = asyncio.Semaphore(a.concurrency)
    counter = [0]

    async def episode(r, k, pids):
        searches = []

        async def retrieve(query, topk):
            hits = await retriever(query, topk)
            tt = [hit_fields(h) for h in hits]
            searches.append({"t": len(searches) + 1, "query": query, "titles": [x[0] for x in tt], "texts": [x[1] for x in tt],
                             "doc_ids": [x[2] for x in tt]})
            return hits

        async with sem:
            ep = await run_episode(pids, make_generate(engine, SamplingParams, (r["id"], k), counter), retrieve, tok, cfg)
        text = tok.decode(ep.response_ids, skip_special_tokens=True)
        ans, status = parse(strip_environment_text(text))
        return {"text": text, "finish": ep.finish, "n_search": ep.n_search, "searches": searches, "n_invalid": ep.n_invalid,
                "n_forced": ep.n_forced, "cap_hit": ep.finish == "length", "answer": ans, "parse": status,
                "correct": int(ans is not None and cover_match(ans, r["answers"]) == 1.0),
                "strict": int(alias_match_strict(text, r["answers"])),
                "segments": [[s.role, s.kind, len(s.ids)] for s in ep.segments], "response_ids": list(ep.response_ids)}

    async def question(r):
        pids = tok.encode(make_prompt("P2", kind, tok, r["question"]), add_special_tokens=False)
        S = await asyncio.gather(*[episode(r, k, pids) for k in range(N)])
        return {"id": r["id"], "n_hops": r["n_hops"], "question": r["question"], "answers": r["answers"],
                "prompt_ids": pids, "samples": S}

    res = await asyncio.gather(*[question(r) for r in rows])
    with open(f"{out}/rollouts.jsonl", "w") as f:
        for q in res:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    meta = {"model": a.model, "model_path": path, "prompt": "P2", "cfg": cfg.__dict__, "n_questions": len(rows), "n_samples": N,
            "prefix_caching": False, "retrieval_queries": retriever.n_queries, "wall_s": round(time.time() - t0, 1),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "pilot": a.pilot, **git_meta()}
    json.dump(meta, open(f"{out}/rollout_run.json", "w"), indent=2)
    print(json.dumps(meta), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--concurrency", type=int, default=1024)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
