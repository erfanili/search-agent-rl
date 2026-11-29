#!/usr/bin/env python
"""E009 Part A: forced depth with own queries, gold queries and gold evidence (one model, P2, closed corpus).

  CUDA_VISIBLE_DEVICES=4 .venv-verl/bin/python scripts/exp/E009_partA.py --model qwen3b-instruct [--pilot]

Questions: ids_partA.txt (300; 100 per hop count) or pilot_ids.txt (20). For each question with n_hops = h:
  CB (k = 0, closed book; shared by the three conditions) and, for k = 1 .. min(h, 4), OWN-k, GOLDQ-k, GOLDDOC-k.
5 samples per cell. Episode: agent.search_r1_rollout.run_episode with RolloutConfig(max_turns=6, topk=3,
max_obs_tokens=500, response_length=4096, invalid_action="retry", depth_policy="exact:k") (k = 0: exact:0, the
environment writes <answer>); generation as E008 (T 0.7, top_p 1.0, max_tokens min(512, 8192 - context), md5 seed per
(id, cond, k, sample, turn)); vLLM, bf16, prefix caching off.
  OWN-k    the model's own queries, retrieval top-3 from the closed corpus (localhost:8001).
  GOLDQ-k  in the content part of forced search i (after the environment's <search>), the model's own query is
           sampled and logged, then replaced in the context by hop i's resolved gold sub-question
           (E008 sub_question_resolved): the sampled text "<query> </search>" becomes "<gold> </search>" with the
           model's whitespace kept (Erfan 2026-11-28: the context shows the gold query). Retrieval with the gold query.
  GOLDDOC-k as GOLDQ, but no retrieval call: the <information> block of search i holds hop i's gold support
           paragraph (closed-corpus document support_doc_id, same "title"\\ntext format as the server's hits).
Logged per episode: text, every search (t, query used, own query, titles, texts, doc ids), n_search, finish, answer,
parse status (E002 parse), strict (alias_match_strict) and correct (E001 rule, cover_match).
Output: $DATA_ROOT/logs/E009[/pilot]/partA/<model>/{samples.jsonl (one row per question x cond x k), run.json}
"""
import argparse, asyncio, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E009_common import MAX_MODEL_LEN, URL, git_meta, gold_docs, ids, make_generate, out_dir, rows_by_id  # noqa: E402
from agent.qa_metrics import cover_match, strip_environment_text  # noqa: E402
from agent.reward import alias_match_strict  # noqa: E402
from agent.search_r1_rollout import RolloutConfig, run_episode  # noqa: E402
from E002_run import parse  # noqa: E402
from E008_prompts import make_prompt  # noqa: E402
from E008_rollout import UrlRetriever, hit_fields, model_path  # noqa: E402

N = 5


async def main_async(a):
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    R = rows_by_id()
    rows = [R[i] for i in ids("partA", a.pilot)]
    out = out_dir(a.pilot, "partA", a.model)
    path, kind = model_path(a.model)
    docs = gold_docs()
    t0 = time.time()
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(model=path, dtype="bfloat16", seed=0, max_model_len=MAX_MODEL_LEN,
                                                             gpu_memory_utilization=0.85, enable_prefix_caching=False))
    tok = await engine.get_tokenizer()
    retriever = UrlRetriever(URL, topk=3)
    sem = asyncio.Semaphore(a.concurrency)
    counter = [0]

    async def episode(r, cond, k, j, prompt_ids):
        searches, own = [], []

        def hook(ctx, stop, out_ids):
            # content part of a forced search: replace the model's query by hop i's gold sub-question
            if cond == "OWN" or list(stop) != ["</search>"]:
                return out_ids
            i = len(own)
            txt = tok.decode(out_ids)
            q = txt.split("</search>")[0]
            own.append(q.strip())
            gold = r["hops"][i]["sub_question_resolved"]
            new = (q.replace(q.strip(), gold, 1) if q.strip() else f" {gold} ") + "</search>"
            return tok.encode(new, add_special_tokens=False)

        async def retrieve(query, topk):
            i = len(searches)
            if cond == "GOLDDOC":
                hits = [docs[str(r["hops"][i]["support_doc_id"])]]
            else:
                hits = await retriever(query, topk)
            tt = [hit_fields(h) for h in hits]
            searches.append({"t": i + 1, "query": query, "own_query": own[i] if cond != "OWN" else query,
                             "titles": [x[0] for x in tt], "texts": [x[1] for x in tt], "doc_ids": [x[2] for x in tt]})
            return hits

        cfg = RolloutConfig(max_turns=6, topk=3, max_obs_tokens=500, response_length=4096, invalid_action="retry",
                            depth_policy=f"exact:{k}")
        gen = make_generate(engine, SamplingParams, (r["id"], cond, k, j), counter, hook)
        async with sem:
            ep = await run_episode(prompt_ids, gen, retrieve, tok, cfg)
        text = tok.decode(ep.response_ids, skip_special_tokens=True)
        ans, status = parse(strip_environment_text(text))
        return {"text": text, "finish": ep.finish, "n_search": ep.n_search, "searches": searches,
                "n_forced": ep.n_forced, "n_overridden": ep.n_overridden, "n_response_tokens": len(ep.response_ids),
                "answer": ans, "parse": status,
                "correct": int(ans is not None and cover_match(ans, r["answers"]) == 1.0),
                "strict": int(alias_match_strict(text, r["answers"]))}

    async def cell(r, cond, k, pids):
        S = await asyncio.gather(*[episode(r, cond, k, j, pids) for j in range(N)])
        return {"id": r["id"], "n_hops": r["n_hops"], "cond": cond, "k": k, "samples": S}

    jobs = []
    for r in rows:
        pids = tok.encode(make_prompt("P2", kind, tok, r["question"]), add_special_tokens=False)
        jobs.append(cell(r, "CB", 0, pids))
        for k in range(1, min(r["n_hops"], 4) + 1):
            for cond in ("OWN", "GOLDQ", "GOLDDOC"):
                jobs.append(cell(r, cond, k, pids))
    res = await asyncio.gather(*jobs)
    with open(f"{out}/samples.jsonl", "w") as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    meta = {"model": a.model, "model_path": path, "prompt": "P2", "prompt_type": kind, "n_questions": len(rows),
            "n_cells": len(res), "n_samples": N, "prefix_caching": False, "retrieval_queries": retriever.n_queries,
            "wall_s": round(time.time() - t0, 1), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "pilot": a.pilot, **git_meta()}
    json.dump(meta, open(f"{out}/run.json", "w"), indent=2)
    print(json.dumps(meta), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--concurrency", type=int, default=1024)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
