"""E009 shared helpers: paths, question sets, gold documents, decision points at the action tag, vLLM generate."""
import hashlib, json, os, subprocess, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent.paths import DATA  # noqa: E402

E = os.path.join(DATA, "logs", "E009")
E8 = os.path.join(DATA, "logs", "E008")
SET = os.path.join(DATA, "data", "e008_mh.jsonl")
CORPUS = os.path.join(DATA, "corpus_musique", "parquet", "train-00000-of-00001.parquet")
URL = "http://127.0.0.1:8001"
MODELS = ["qwen3b-instruct", "E006-S-s0", "qwen7b-instruct"]
MAX_MODEL_LEN = 8192


def out_dir(pilot, *parts):
    d = os.path.join(E, "pilot" if pilot else "", *parts)
    os.makedirs(d, exist_ok=True)
    return d


def rows_by_id():
    return {r["id"]: r for r in map(json.loads, open(SET))}


def ids(name, pilot=False):
    """name: partA (300) or partB (628); pilot: the 20 pilot ids (a subset of partA)."""
    return open(os.path.join(E, "pilot_ids.txt" if pilot else f"ids_{name}.txt")).read().split()


def gold_docs():
    import pandas as pd
    d = pd.read_parquet(CORPUS)
    return {str(i): {"id": str(i), "contents": f'"{t}"\n{x}'} for i, t, x in zip(d["id"], d["title"], d["text"])}


def seed_of(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def make_generate(engine, SamplingParams, seed_parts, counter, hook=None):
    """Per-episode generate(context_ids, stop) as in E008 (T 0.7, top_p 1, max_tokens min(512, 8192 - context),
    md5 seed per (seed_parts, turn)). hook(context_ids, stop, ids) -> ids may rewrite the sampled ids."""
    turn = [0]

    async def generate(context_ids, stop):
        counter[0] += 1
        seed = seed_of(*seed_parts, turn[0])
        turn[0] += 1
        sp = SamplingParams(temperature=0.7, top_p=1.0, seed=seed, stop=list(stop), include_stop_str_in_output=True,
                            max_tokens=max(1, min(512, MAX_MODEL_LEN - len(context_ids))))
        final = None
        async for o in engine.generate({"prompt_token_ids": list(context_ids)}, sp, request_id=f"r-{counter[0]}"):
            final = o
        out = list(final.outputs[0].token_ids)
        return hook(context_ids, stop, out) if hook else out

    return generate


def token_starts(tok, ids):
    """Character start of each token in tok.decode(ids) (cumulative decoding, as E003 token_spans)."""
    starts, prev = [], 0
    for i in range(len(ids)):
        starts.append(prev)
        prev = len(tok.decode(ids[: i + 1]))
    return starts


def tag_points(tok, response_ids, segments):
    """Decision points right before the model emits <search> or <answer> (E009 Part B).
    For each model segment of kind search / answer (a free turn: reasoning + tag + content), the point is the start
    of the token containing the tag's "<"; s5_pos = index of the token that starts right after the "<" (None if the
    "<" is not followed by a token boundary). Forced turns ([model think] [env forced_<tag>] ...) give a point at the
    end of the think segment with forced=True (the environment, not the model, wrote the tag).
    Invalid turns are not decision points. d = 1 + searches before the point.
    -> [{"offset", "s5_pos", "action", "d", "forced", "lt_merged"}]"""
    out, off, n_search = [], 0, 0
    for k, (role, kind, n) in enumerate(segments):
        if role == "model" and kind in ("search", "answer") and not (k > 0 and segments[k - 1][1].startswith("forced_")):
            seg = response_ids[off: off + n]
            text = tok.decode(seg)
            pos = text.find(f"<{kind}>")
            if pos >= 0:
                st = token_starts(tok, seg)
                i = max(j for j, s in enumerate(st) if s <= pos)
                s5 = off + st.index(pos + 1) if (pos + 1) in st else None
                out.append({"offset": off + i, "s5_pos": s5, "action": kind, "d": 1 + n_search, "forced": False,
                            "lt_merged": st[i] != pos})
        if role == "env" and kind.startswith("forced_"):
            out.append({"offset": off, "s5_pos": None, "action": kind[len("forced_"):], "d": 1 + n_search, "forced": True,
                        "lt_merged": False})
        if role == "env" and kind == "information":
            n_search += 1
        off += n
    return out


def git_meta():
    git = lambda *c: subprocess.run(["git", "-C", ROOT, *c], capture_output=True, text=True).stdout.strip()
    return {"git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty_files": len(git("status", "--porcelain").splitlines())}
