#!/usr/bin/env python
"""E011 Part B solvability labels: GOLDDOC at k = n_hops and a free P2-MH rollout, 3 samples each (one model, one shard).

  CUDA_VISIBLE_DEVICES=4 .venv-verl/bin/python scripts/exp/E011_partB.py --model qwen3b-instruct --shard 0 --n-shards 8 [--pilot]

Rows: $DATA_ROOT/data/e011_pool_reduced.jsonl (E011_pool_reduced.py); shard = rows with index % n_shards == shard
(pilot: the first 20 rows of each source, all in shard 0).
GOLDDOC (E009 Part A procedure, P2 prompt): exact:k with k = n_hops, max_turns 6, 4,096-token response, 500-token
  observations, T 0.7, top_p 1.0, max_tokens min(512, 8192 - context), md5 seed (id, "golddoc", sample, turn). The
  model writes its own query at each forced search (Erfan 2026-11-28: no gold sub-question); the <information> block
  of search i holds hop i's gold paragraph only (no retrieval; Search-R1 format, cut to 500 tokens as E009).
Free (P2-MH prompt): max:6 (E009_rollout settings), seed (id, "free", sample, turn); retrieval top-3 from the
  MuSiQue train corpus (port 8002) for MuSiQue, wiki-18 (port 8000) for HotpotQA / 2Wiki (Erfan 2026-11-28).
Scores per sample: strict (alias_match_strict), E001 (cover_match on the parsed answer), token-F1 (parsed answer,
  0 if none), parse status, n_search, finish.
Output: $DATA_ROOT/logs/E011[/pilot]/partB/<model>/shard_<i>.jsonl (+ shard_<i>.run.json)
"""
import argparse, asyncio, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E009_common import MAX_MODEL_LEN, git_meta, make_generate  # noqa: E402
from agent.paths import DATA  # noqa: E402
from agent.qa_metrics import cover_match, strip_environment_text, token_f1  # noqa: E402
from agent.reward import alias_match_strict  # noqa: E402
from agent.search_r1_rollout import RolloutConfig, run_episode  # noqa: E402
from E002_run import parse  # noqa: E402
from E008_prompts import make_prompt  # noqa: E402
from E008_rollout import UrlRetriever, hit_fields, model_path  # noqa: E402

E11 = os.path.join(DATA, "logs", "E011")
POOL = os.path.join(DATA, "data", "e011_pool_reduced.jsonl")   # reduced pools (Erfan 2026-11-28; E011_pool_reduced.py)
N = 3
URLS = {"musique": "http://127.0.0.1:8002", "hotpotqa": "http://127.0.0.1:8000", "2wiki": "http://127.0.0.1:8000"}


def pool_rows(shard, n_shards, pilot):
    rows = [json.loads(l) for l in open(POOL)]
    if pilot:
        out = []
        for s in ("musique", "hotpotqa", "2wiki"):
            out += [r for r in rows if r["source"] == s][:20]
        return out
    return [r for i, r in enumerate(rows) if i % n_shards == shard]


async def main_async(a):
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    rows = pool_rows(a.shard, a.n_shards, a.pilot)
    out = os.path.join(E11, "pilot" if a.pilot else "", "partB", a.model)
    os.makedirs(out, exist_ok=True)
    path, kind = model_path(a.model)
    t0 = time.time()
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(model=path, dtype="bfloat16", seed=0, max_model_len=MAX_MODEL_LEN,
                                                             gpu_memory_utilization=0.85, enable_prefix_caching=False))
    tok = await engine.get_tokenizer()
    R = {s: UrlRetriever(u, topk=3) for s, u in URLS.items()}
    sem = asyncio.Semaphore(a.concurrency)
    counter = [0]

    def score(r, ep):
        text = tok.decode(ep.response_ids, skip_special_tokens=True)
        ans, status = parse(strip_environment_text(text))
        return {"strict": int(alias_match_strict(text, r["answers"])),
                "correct": int(ans is not None and cover_match(ans, r["answers"]) == 1.0),
                "f1": round(token_f1(ans, r["answers"]), 4) if ans is not None else 0.0, "answer": ans, "parse": status,
                "n_search": ep.n_search, "finish": ep.finish, "n_forced": ep.n_forced, "text": text}

    async def golddoc(r, j, pids):
        searches = []

        async def retrieve(query, topk):
            i = len(searches)
            searches.append({"query": query, "doc_id": r["gold_docs"][i]["id"]})
            return [r["gold_docs"][i]]

        cfg = RolloutConfig(max_turns=6, topk=3, max_obs_tokens=500, response_length=4096, invalid_action="retry",
                            depth_policy=f"exact:{r['n_hops']}")
        async with sem:
            ep = await run_episode(pids, make_generate(engine, SamplingParams, (r["id"], "golddoc", j), counter), retrieve, tok, cfg)
        return dict(score(r, ep), searches=searches)

    async def free(r, j, pids):
        searches = []

        async def retrieve(query, topk):
            hits = await R[r["source"]](query, topk)
            searches.append({"query": query, "titles": [hit_fields(h)[0] for h in hits]})
            return hits

        cfg = RolloutConfig(max_turns=6, topk=3, max_obs_tokens=500, response_length=4096, invalid_action="retry", depth_policy="max:6")
        async with sem:
            ep = await run_episode(pids, make_generate(engine, SamplingParams, (r["id"], "free", j), counter), retrieve, tok, cfg)
        return dict(score(r, ep), searches=searches)

    async def question(r):
        p2 = tok.encode(make_prompt("P2", kind, tok, r["question"]), add_special_tokens=False)
        pmh = tok.encode(make_prompt("P2-MH", kind, tok, r["question"]), add_special_tokens=False)
        G = await asyncio.gather(*[golddoc(r, j, p2) for j in range(N)])
        F = await asyncio.gather(*[free(r, j, pmh) for j in range(N)])
        return {"id": r["id"], "source": r["source"], "n_hops": r["n_hops"], "type": r["type"], "golddoc": G, "free": F}

    res = await asyncio.gather(*[question(r) for r in rows])
    with open(f"{out}/shard_{a.shard}.jsonl", "w") as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    meta = {"model": a.model, "model_path": path, "shard": a.shard, "n_shards": a.n_shards, "n_questions": len(rows), "n_samples": N,
            "prefix_caching": False, "retrieval_queries": {s: x.n_queries for s, x in R.items()}, "wall_s": round(time.time() - t0, 1),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "pilot": a.pilot, **git_meta()}
    json.dump(meta, open(f"{out}/shard_{a.shard}.run.json", "w"), indent=2)
    print(json.dumps(meta), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--concurrency", type=int, default=1024)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
