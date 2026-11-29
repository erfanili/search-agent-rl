#!/usr/bin/env python
"""E009 Part B signals S4 (hidden states) and S5 (margin) at every decision point (one model; transformers, no generation).

  CUDA_VISIBLE_DEVICES=4 .venv-verl/bin/python scripts/exp/E009_hidden.py --model qwen3b-instruct [--pilot]

Input: partB/<model>/{rollouts.jsonl, points.jsonl}. Per point, context = prompt + response[:offset] (right before the
token holding the tag's "<").
S4  hidden state of the context's last token at layers 4, 8, ..., L (L = 36 for 3B: includes the pre-registered 24;
    L = 28 for 7B: includes 20); hidden_states[i] = output of block i, hidden_states[L] after the final norm (as
    E003_hidden.py). bf16 model, saved as float32.
S5  as E003: log p(id("search")) - log p(id("answer")) at the position after the "<" token (forward pass on
    context + response[offset:s5_pos], i.e. the token holding "<"; ids = second token of tok.encode("<search>") /
    tok.encode("<answer>")). Missing when no token boundary follows the "<" (s5_pos None) or the point is forced.
Both come from one forward pass over context + the "<" token (S4 read at the context's last position).
Output: partB/<model>/{hidden.npz (layers, H[n_points, n_layers, d], point order = points.jsonl), s5.jsonl, hidden_run.json}
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E009_common import out_dir  # noqa: E402
from E008_rollout import model_path  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    d0 = out_dir(a.pilot, "partB", a.model)
    Q = {}
    for l in open(f"{d0}/rollouts.jsonl"):
        q = json.loads(l)
        Q[q["id"]] = q
    P = [json.loads(l) for l in open(f"{d0}/points.jsonl")]
    path, _ = model_path(a.model)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    L = model.config.num_hidden_layers
    layers = list(range(4, L + 1, 4))
    if layers[-1] != L:
        layers.append(L)
    sid, aid = tok.encode("<search>", add_special_tokens=False)[1], tok.encode("<answer>", add_special_tokens=False)[1]
    H = np.zeros((len(P), len(layers), model.config.hidden_size), np.float32)
    reasons, ctx_len = {}, []
    with open(f"{d0}/s5.jsonl", "w") as f, torch.no_grad():
        for n, x in enumerate(P):
            q = Q[x["id"]]
            resp = q["samples"][x["ep"]]["response_ids"]
            ctx = q["prompt_ids"] + resp[: x["offset"]]
            ok = x["s5_pos"] is not None and not x["forced"]
            ids = ctx + (resp[x["offset"]: x["s5_pos"]] if ok else [])
            ctx_len.append(len(ctx))
            o = model(torch.tensor([ids], device="cuda"), output_hidden_states=True)
            hs = o.hidden_states
            assert len(hs) == L + 1
            H[n] = torch.stack([hs[l][0, len(ctx) - 1] for l in layers]).float().cpu().numpy()
            rec = {"id": x["id"], "ep": x["ep"], "d": x["d"], "s5": None,
                   "reason": "forced" if x["forced"] else "no_boundary_after_lt" if x["s5_pos"] is None else "ok"}
            if ok:
                lp = torch.log_softmax(o.logits[0, -1].float(), -1)
                rec.update(lt_token=tok.decode(resp[x["offset"]: x["s5_pos"]]), lp_search=lp[sid].item(), lp_answer=lp[aid].item(),
                           s5=(lp[sid] - lp[aid]).item())
            reasons[rec["reason"]] = reasons.get(rec["reason"], 0) + 1
            f.write(json.dumps(rec) + "\n")
    np.savez(f"{d0}/hidden.npz", layers=np.array(layers), H=H)
    meta = {"model": a.model, "model_path": path, "n_points": len(P), "layers": layers, "H_shape": list(H.shape),
            "context_tokens_min_max": [min(ctx_len), max(ctx_len)] if ctx_len else None,
            "tag_token_ids": {"search": sid, "answer": aid}, "s5_reasons": reasons, "wall_s": round(time.time() - t0, 1),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
    json.dump(meta, open(f"{d0}/hidden_run.json", "w"), indent=2)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
