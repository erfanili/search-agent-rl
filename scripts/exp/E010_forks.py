#!/usr/bin/env python
"""E010 evidence interventions: paired forks (one model).

  CUDA_VISIBLE_DEVICES=4 .venv-verl/bin/python scripts/exp/E010_forks.py --model qwen3b-instruct [--pilot]

Questions: E009 Part A's 300 (pilot: E009 pilot_ids.txt, 20 of them). Prompt P2, closed corpus (port 8001), top-3,
prefix caching off, generation as E008/E009 (T 0.7, top_p 1.0, max_tokens min(512, 8192 - context), md5 seeds).

Base episodes (Erfan 2026-11-28): free P2 episodes (max:6, max_turns 6, 4,096-token response, 500-token observations),
seeds (id, "base", t), t = 0..9, drawn in order until both forks are found or 10 have been drawn.
  Fork 1 base = the first episode that emits a <search>; fork point = right after the model's first search
          segment (... </search>), before the <information> block.
  Fork 2 base = the first episode with a search whose retrieval covers a hop not covered by earlier searches of the
          episode (E008 alias rule: an alias occurs in a passage's title + text); fork point = right after that
          search's segment.
  Questions without such an episode are skipped for that fork and counted.
Branches (the <information> block after the fork search):
  fork 1: REAL (the base episode's own block, ids reused), INJECT-ALL (gold support paragraphs of all hops, hop order;
          for > 3 hops hops 3.. are concatenated into the third passage: its body is hop 3's text, then for each later
          hop a line "(Title: <title>) <text>"), INJECT-PART (all hops except the last; 2 hops: 1 passage).
          INJECT blocks are not cut to 500 tokens* (so they hold the gold paragraphs exactly).
  fork 2: REAL, DROP (top-3 of the same query among the top-100, excluding every passage whose title + text contains a
          gold alias of any hop of the question; cut to 500 tokens as REAL).
Continuations: 5 per branch, seeds (id, fork, "cont", j) shared across the branches of a fork; free after the fork
with at most 6 searches in total (max:r, max_turns r, r = 6 - searches up to and including the fork search),
response budget 4,096 - prefix response tokens - block tokens.
Recorded per continuation: next action (first search / answer tag the model writes after the block; forced if the
environment wrote it), further searches, strict (alias_match_strict), E001 (cover_match), token-F1 (parsed answer,
0 if none), parse status, coverage (alias rule, all passages in the full episode incl. the branch block).
Output: $DATA_ROOT/logs/E010[/pilot]/<model>/{base.jsonl, forks.jsonl, run.json}
"""
import argparse, asyncio, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E009_common import MAX_MODEL_LEN, URL, git_meta, gold_docs, ids, make_generate, rows_by_id  # noqa: E402
from agent.paths import DATA  # noqa: E402
from agent.qa_metrics import cover_match, strip_environment_text, token_f1  # noqa: E402
from agent.reward import alias_match_strict  # noqa: E402
from agent.search_r1_rollout import RolloutConfig, information_ids, run_episode  # noqa: E402
from E002_run import parse  # noqa: E402
from E008_prompts import make_prompt  # noqa: E402
from E008_rollout import UrlRetriever, hit_fields, model_path  # noqa: E402
from E008_tables import contains  # noqa: E402

E10 = os.path.join(DATA, "logs", "E010")
N, TRIES, MAXS = 5, 10, 6


def covers(row, title, text):
    return [i for i, h in enumerate(row["hops"]) if contains(h["aliases"], title + " " + text)]


def inject_docs(row, docs, part):
    hops = row["hops"][:-1] if part else row["hops"]
    D = [docs[str(h["support_doc_id"])] for h in hops]
    if len(D) <= 3:
        return D
    t3, _, x3 = D[2]["contents"].partition("\n")
    for d in D[3:]:
        t, _, x = d["contents"].partition("\n")
        x3 += f"\n(Title: {t}) {x}"
    return D[:2] + [{"id": "+".join(x["id"] for x in D[2:]), "contents": f"{t3}\n{x3}"}]


async def main_async(a):
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    R = rows_by_id()
    rows = [R[i] for i in ids("partA", a.pilot)]
    out = os.path.join(E10, "pilot" if a.pilot else "", a.model)
    os.makedirs(out, exist_ok=True)
    path, kind = model_path(a.model)
    docs = gold_docs()
    t0 = time.time()
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(model=path, dtype="bfloat16", seed=0, max_model_len=MAX_MODEL_LEN,
                                                             gpu_memory_utilization=0.85, enable_prefix_caching=False))
    tok = await engine.get_tokenizer()
    ret3, ret100 = UrlRetriever(URL, topk=3), UrlRetriever(URL, topk=100)
    sem = asyncio.Semaphore(a.concurrency)
    counter = [0]

    def logged_retrieve(log, pre=None):
        async def retrieve(query, topk):
            hits = await ret3(query, topk)
            tt = [hit_fields(h) for h in hits]
            log.append({"query": query, "titles": [x[0] for x in tt], "texts": [x[1] for x in tt], "doc_ids": [x[2] for x in tt]})
            return hits
        return retrieve

    def text_of(ids_):
        return tok.decode(ids_, skip_special_tokens=True)

    async def base(r, pids):
        f1 = f2 = None
        tried = []
        for t in range(TRIES):
            log = []
            cfg = RolloutConfig(max_turns=MAXS, topk=3, max_obs_tokens=500, response_length=4096, invalid_action="retry",
                                depth_policy=f"max:{MAXS}")
            async with sem:
                ep = await run_episode(pids, make_generate(engine, SamplingParams, (r["id"], "base", t), counter),
                                       logged_retrieve(log), tok, cfg)
            segs = [[s.role, s.kind, len(s.ids)] for s in ep.segments]
            resp = list(ep.response_ids)
            # search segment ends, in order, with the block after each
            ends, off, k = [], 0, 0
            for i, (role, kd, n) in enumerate(segs):
                off += n
                if role == "model" and kd == "search" and i + 1 < len(segs) and segs[i + 1][1] == "information":
                    ends.append((off, off + segs[i + 1][2]))
            info = {"t": t, "n_search": ep.n_search, "finish": ep.finish, "segments": segs, "response_ids": resp,
                    "searches": log, "text": text_of(resp)}
            tried.append({"t": t, "n_search": ep.n_search, "finish": ep.finish})
            if f1 is None and ends:
                f1 = dict(info, fork_search=1, cut=ends[0][0], block_end=ends[0][1])
            if f2 is None:
                cov = set()
                for j, x in enumerate(log[: len(ends)]):
                    c = set(i for a_, b_ in zip(x["titles"], x["texts"]) for i in covers(r, a_, b_))
                    if c - cov:
                        f2 = dict(info, fork_search=j + 1, cut=ends[j][0], block_end=ends[j][1], new_hops=sorted(c - cov))
                        break
                    cov |= c
            if f1 is not None and f2 is not None:
                break
        return f1, f2, tried

    async def cont(r, pids, b, fork, branch, block, hits_meta, j):
        prefix = b["response_ids"][: b["cut"]]
        ctx = pids + prefix + block
        rem = MAXS - b["fork_search"]
        budget = 4096 - len(prefix) - len(block)
        log = []
        cfg = RolloutConfig(max_turns=rem, topk=3, max_obs_tokens=500, response_length=max(1, budget), invalid_action="retry",
                            depth_policy=f"max:{rem}")
        async with sem:
            ep = await run_episode(ctx, make_generate(engine, SamplingParams, (r["id"], fork, "cont", j), counter),
                                   logged_retrieve(log), tok, cfg)
        segs = [[s.role, s.kind, len(s.ids)] for s in ep.segments]
        nxt, forced = None, False
        for k_, (role, kd, n) in enumerate(segs):
            if role == "env" and kd.startswith("forced_"):
                nxt, forced = kd[len("forced_"):], True
                break
            if role == "model" and kd in ("search", "answer"):
                nxt = kd
                break
        cont_text = text_of(ep.response_ids)
        full = text_of(prefix + block + list(ep.response_ids))
        ans, status = parse(strip_environment_text(cont_text))
        seen = [(t_, x_) for x in b["searches"][: b["fork_search"] - 1] for t_, x_ in zip(x["titles"], x["texts"])]
        seen += hits_meta + [(t_, x_) for x in log for t_, x_ in zip(x["titles"], x["texts"])]
        cov = sorted(set(i for t_, x_ in seen for i in covers(r, t_, x_)))
        return {"j": j, "next_action": nxt, "next_forced": forced, "n_further": ep.n_search, "finish": ep.finish,
                "answer": ans, "parse": status, "strict": int(alias_match_strict(cont_text, r["answers"])),
                "correct": int(ans is not None and cover_match(ans, r["answers"]) == 1.0),
                "f1": token_f1(ans, r["answers"]) if ans is not None else 0.0, "covered": cov, "n_covered": len(cov),
                "searches": log, "text": cont_text, "full_text": full}

    async def branches(r, pids, b, fork):
        prefix_q = b["searches"][b["fork_search"] - 1]["query"]
        B = {}
        real = b["response_ids"][b["cut"]: b["block_end"]]
        x = b["searches"][b["fork_search"] - 1]
        B["REAL"] = (real, list(zip(x["titles"], x["texts"])), {"doc_ids": x["doc_ids"]})
        if fork == 1:
            for name, part in (("INJECT-ALL", False), ("INJECT-PART", True)):
                D = inject_docs(r, docs, part)
                blk = information_ids(tok, D, 10 ** 9)
                tt = [hit_fields(d) for d in D]
                B[name] = (blk, [(t_, x_) for t_, x_, _ in tt], {"doc_ids": [d["id"] for d in D], "block_tokens": len(blk)})
        else:
            hits = await ret100(prefix_q, 100)
            keep, n_ex = [], 0
            for h in hits:
                t_, x_, i_ = hit_fields(h)
                if covers(r, t_, x_):
                    n_ex += 1
                    continue
                keep.append(h)
                if len(keep) == 3:
                    break
            blk = information_ids(tok, keep, 500)
            tt = [hit_fields(h) for h in keep]
            B["DROP"] = (blk, [(t_, x_) for t_, x_, _ in tt],
                         {"doc_ids": [i_ for _, _, i_ in tt], "n_excluded_before_top3": n_ex, "n_kept": len(keep)})
        res = {}
        for name, (blk, hm, meta) in B.items():
            S = await asyncio.gather(*[cont(r, pids, b, fork, name, blk, hm, j) for j in range(N)])
            res[name] = {**meta, "block_text": tok.decode(blk), "samples": S}
        return res

    async def question(r):
        pids = tok.encode(make_prompt("P2", kind, tok, r["question"]), add_special_tokens=False)
        f1, f2, tried = await base(r, pids)
        rec = {"id": r["id"], "n_hops": r["n_hops"], "question": r["question"], "answers": r["answers"], "tries": tried,
               "fork1": None, "fork2": None}
        jobs = [branches(r, pids, f, k) if f else None for k, f in ((1, f1), (2, f2))]
        got = await asyncio.gather(*[j for j in jobs if j is not None])
        it = iter(got)
        for k, f in ((1, f1), (2, f2)):
            if f:
                rec[f"fork{k}"] = {"base_t": f["t"], "fork_search": f["fork_search"], "new_hops": f.get("new_hops"),
                                   "prefix_text": text_of(f["response_ids"][: f["cut"]]),
                                   "query": f["searches"][f["fork_search"] - 1]["query"], "branches": next(it)}
        return rec, {"id": r["id"], "f1": f1, "f2": f2, "prompt_ids": pids}

    res = await asyncio.gather(*[question(r) for r in rows])
    with open(f"{out}/forks.jsonl", "w") as f, open(f"{out}/base.jsonl", "w") as g:
        for rec, b in res:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            g.write(json.dumps(b, ensure_ascii=False) + "\n")
    meta = {"model": a.model, "model_path": path, "prompt": "P2", "prompt_type": kind, "n_questions": len(rows),
            "n_fork1": sum(x[0]["fork1"] is not None for x in res), "n_fork2": sum(x[0]["fork2"] is not None for x in res),
            "n_base_episodes": sum(len(x[0]["tries"]) for x in res), "n_cont": N, "tries": TRIES, "prefix_caching": False,
            "retrieval_queries": ret3.n_queries + ret100.n_queries, "wall_s": round(time.time() - t0, 1),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "pilot": a.pilot, **git_meta()}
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
