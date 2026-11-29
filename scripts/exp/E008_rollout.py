#!/usr/bin/env python
"""E008 Part B rollouts: one model x one prompt on the E008 multi-hop set (MuSiQue 900 + 2Wiki 400), 5 episodes each.

  CUDA_VISIBLE_DEVICES=4 .venv-verl/bin/python scripts/exp/E008_rollout.py --model qwen3b-instruct --cond P2 [--pilot] [--save-contexts]

Episode: agent.search_r1_rollout.run_episode with RolloutConfig(max_turns=6, topk=3, max_obs_tokens=500,
response_length=4096, invalid_action="retry", depth_policy="max:6"): at most 6 searches, then the environment writes
<answer> (card). Per turn temperature 0.7, top_p 1.0, max_tokens = min(512, 8192 - context), stop strings from the
rollout, md5 request seed per (id, sample, turn) (as E002 / E004_eval). vLLM AsyncLLMEngine, bf16, max_model_len 8192,
gpu mem 0.85, enable_prefix_caching=False (card), seed 0. Retrieval top-3 (E002 BatchRetriever logic), rev 2:
MuSiQue questions -> the closed-corpus server localhost:8001 (21,100 MuSiQue-Ans dev paragraphs); 2Wiki and HotpotQA
-> wiki-18 localhost:8000.
Prompts: E008_prompts (P2, P6 = E002; P2-MH new); plain text for base / Search-R1, chat template for instruct and
the RL checkpoints (as E002 / E004).
Models: qwen3b-base, qwen3b-instruct, searchr1-3b, qwen7b-instruct (E001_prompts.MODELS); E006-S-s0, E006-O-s0,
E007-N-s0 = $DATA_ROOT/logs/<exp>/<run>/hf/step_100 (chat).
Per episode logged: response text, every search (step index t = 1.., query, retrieved titles and passage texts),
retrieved doc ids, n_search, finish, cap_hit (finish == "length", the 4,096-token episode cap), answer + parse status (E002 parse),
correct (E001 rule: cover_match) and strict (alias_match_strict), segment summary [(role, kind, n_tokens)].
--save-contexts: also the response token ids of sample 0 (Part C needs the context at each decision point).
--pilot: the 50 pilot ids ($DATA_ROOT/logs/E008/pilot/ids.txt), output under logs/E008/pilot/ (rev-1 pilot kept in
logs/E008/pilot_rev1/).
Output: $DATA_ROOT/logs/E008[/pilot]/rollouts/<model>/<cond>/{samples.jsonl, run.json}
"""
import argparse, asyncio, hashlib, json, os, subprocess, sys, time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import requests  # noqa: E402
from agent.paths import DATA, hf_snapshot  # noqa: E402
from agent.qa_metrics import cover_match, strip_environment_text  # noqa: E402
from agent.reward import alias_match_strict  # noqa: E402
from agent.search_r1_rollout import RolloutConfig, run_episode  # noqa: E402
from E001_prompts import MODELS  # noqa: E402
from E002_run import BatchRetriever, parse  # noqa: E402
from E008_prompts import CONDITIONS, make_prompt  # noqa: E402

SET = os.path.join(DATA, "data", "e008_mh.jsonl")
N = 5
MAX_MODEL_LEN = 8192
URLS = {"musique": "http://127.0.0.1:8001", "2wiki": "http://127.0.0.1:8000", "hotpotqa": "http://127.0.0.1:8000"}
TRAINED = {"E006-S-s0": "E006", "E006-O-s0": "E006", "E007-N-s0": "E007"}


def model_path(tag):
    if tag in TRAINED:
        p = os.path.join(DATA, "logs", TRAINED[tag], tag, "hf", "step_100")
        assert os.path.exists(os.path.join(p, "LOAD_OK.json")), p
        return p, "chat"
    src, kind = MODELS[tag]
    p = src if os.path.isdir(src) else hf_snapshot("models", src)
    assert p and os.path.isdir(p), src
    return p, kind


def hit_fields(h):
    d = h.get("document", h)
    c = d.get("contents", "") if isinstance(d, dict) else str(d)
    title, _, text = c.partition("\n")
    return title.strip('"'), text, str(d.get("id")) if isinstance(d, dict) else None


class UrlRetriever(BatchRetriever):
    """E002 BatchRetriever (same batching window, batch size, retries) posting to its own server URL."""

    def __init__(self, url, **kw):
        super().__init__(**kw)
        self.url = url

    async def _flush(self):
        await asyncio.sleep(self.window)
        batch, self.pending, self.task = self.pending[: self.max_batch], self.pending[self.max_batch:], None
        if self.pending:
            self.task = asyncio.create_task(self._flush())
        qs = [q for q, _ in batch]
        err = None
        for attempt in range(5):
            try:
                r = await asyncio.to_thread(requests.post, f"{self.url}/retrieve",
                                            json={"queries": qs, "topk": self.topk, "return_scores": False}, timeout=600)
                r.raise_for_status()
                res = r.json()["result"]
                break
            except requests.RequestException as e:
                err = e
                await asyncio.sleep(2 ** attempt)
        else:
            for _, f in batch:
                f.set_exception(RuntimeError(f"retrieval failed: {err}"))
            return
        self.n_calls += 1
        self.n_queries += len(qs)
        for (_, f), hits in zip(batch, res):
            f.set_result(hits)


async def main_async(a):
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    rows = [json.loads(l) for l in open(SET)]
    base = os.path.join(DATA, "logs", "E008", "pilot" if a.pilot else "")
    if a.pilot:
        keep = set(open(os.path.join(base, "ids.txt")).read().split())
        rows = [r for r in rows if r["id"] in keep]
    out = os.path.join(base, "rollouts", a.model, a.cond)
    os.makedirs(out, exist_ok=True)
    path, kind = model_path(a.model)
    need = sorted({URLS[r["source"]] for r in rows})
    for u in need:
        print("retrieval server:", u, requests.get(f"{u}/health", timeout=10).json(), flush=True)
    t0 = time.time()
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(model=path, dtype="bfloat16", seed=0, max_model_len=MAX_MODEL_LEN,
                                                             gpu_memory_utilization=0.85, enable_prefix_caching=False))
    tok = await engine.get_tokenizer()
    cfg = RolloutConfig(max_turns=6, topk=3, max_obs_tokens=500, response_length=4096, invalid_action="retry",
                        depth_policy="max:6")
    retrievers = {u: UrlRetriever(u, topk=3) for u in need}
    sem = asyncio.Semaphore(a.concurrency)
    counter = [0]

    async def episode(r, k, prompt_ids):
        turn = [0]
        searches = []

        async def generate(context_ids, stop):
            counter[0] += 1
            seed = int(hashlib.md5(f"{r['id']}|{k}|{turn[0]}".encode()).hexdigest()[:8], 16)
            turn[0] += 1
            sp = SamplingParams(temperature=0.7, top_p=1.0, seed=seed, stop=list(stop), include_stop_str_in_output=True,
                                max_tokens=max(1, min(512, MAX_MODEL_LEN - len(context_ids))))
            final = None
            async for o in engine.generate({"prompt_token_ids": list(context_ids)}, sp, request_id=f"req-{counter[0]}"):
                final = o
            return list(final.outputs[0].token_ids)

        async def retrieve(query, topk):
            hits = await retrievers[URLS[r["source"]]](query, topk)
            tt = [hit_fields(h) for h in hits]
            searches.append({"t": len(searches) + 1, "query": query, "titles": [x[0] for x in tt], "texts": [x[1] for x in tt],
                             "doc_ids": [x[2] for x in tt]})
            return hits

        async with sem:
            ep = await run_episode(prompt_ids, generate, retrieve, tok, cfg)
        text = tok.decode(ep.response_ids, skip_special_tokens=True)
        ans, status = parse(strip_environment_text(text))
        rec = {"text": text, "finish": ep.finish, "n_search": ep.n_search, "searches": searches,
               "n_invalid": ep.n_invalid, "n_forced": ep.n_forced, "n_overridden": ep.n_overridden,
               "n_response_tokens": len(ep.response_ids), "cap_hit": ep.finish == "length",
               "answer": ans, "parse": status,
               "correct": int(ans is not None and cover_match(ans, r["answers"]) == 1.0),
               "strict": int(alias_match_strict(text, r["answers"])),
               "segments": [[s.role, s.kind, len(s.ids)] for s in ep.segments]}
        if a.save_contexts and k == 0:
            rec["response_ids"] = list(ep.response_ids)
        return rec

    async def question(r):
        ids = tok.encode(make_prompt(a.cond, kind, tok, r["question"]), add_special_tokens=False)
        samples = await asyncio.gather(*[episode(r, k, ids) for k in range(N)])
        return {"id": r["id"], "source": r["source"], "type": r["type"], "n_hops": r["n_hops"], "question": r["question"],
                "answers": r["answers"], "prompt_tokens": len(ids), "samples": samples}

    results = await asyncio.gather(*[question(r) for r in rows])
    with open(f"{out}/samples.jsonl", "w") as f:
        for q in results:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    git = lambda *c: subprocess.run(["git", "-C", ROOT, *c], capture_output=True, text=True).stdout.strip()
    meta = {"model": a.model, "model_path": path, "prompt_type": kind, "condition": a.cond, "instruction_demos": CONDITIONS[a.cond],
            "prefix_caching": False, "cfg": cfg.__dict__, "n_questions": len(rows), "n_samples": N, "set": SET, "pilot": a.pilot,
            "example_prompt": make_prompt(a.cond, kind, tok, rows[0]["question"]), "retrieval_queries": {u: x.n_queries for u, x in retrievers.items()},
            "wall_s": round(time.time() - t0, 1), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty_files": len(git("status", "--porcelain").splitlines())}
    json.dump(meta, open(f"{out}/run.json", "w"), indent=2)
    print(json.dumps({k: meta[k] for k in ("model", "condition", "n_questions", "wall_s", "retrieval_queries")}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODELS) + list(TRAINED))
    p.add_argument("--cond", required=True, choices=list(CONDITIONS))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--save-contexts", action="store_true")
    p.add_argument("--concurrency", type=int, default=1024)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
