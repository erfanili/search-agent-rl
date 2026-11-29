#!/usr/bin/env python
"""E009 follow-up 1(a): S4 hidden states at the end of the evidence preceding each decision point (one model).

  CUDA_VISIBLE_DEVICES=4 .venv-verl/bin/python scripts/exp/E009_hidden_info.py --model qwen3b-instruct

Per point (points.jsonl order, forced points included): position = the last token of the (d-1)-th <information>
environment segment of the episode (the token holding the ">" of "</information>", merged with the following
"\n\n" in Qwen's tokenizer); for d = 1, the last prompt token (end of the user turn incl. the chat template's
"<|im_start|>assistant\n", i.e. the position where the model starts writing).* Last-token hidden state at the same
layers as E009_hidden.py. Contexts that coincide (d = 1 within a question) are computed once.
Output: partB/<model>/{hidden_info.npz (layers, H, ctx_len), hidden_info_run.json}
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E009_common import git_meta, out_dir  # noqa: E402
from E008_rollout import model_path  # noqa: E402


def info_ends(segments):
    ends, off = [], 0
    for role, kind, n in segments:
        off += n
        if role == "env" and kind == "information":
            ends.append(off)
    return ends


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    a = p.parse_args()
    d0 = out_dir(False, "partB", a.model)
    Q = {}
    for l in open(f"{d0}/rollouts.jsonl"):
        q = json.loads(l)
        Q[q["id"]] = q
    P = [json.loads(l) for l in open(f"{d0}/points.jsonl")]
    path, _ = model_path(a.model)
    from transformers import AutoModelForCausalLM
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    L = model.config.num_hidden_layers
    layers = list(range(4, L + 1, 4))
    if layers[-1] != L:
        layers.append(L)
    H = np.zeros((len(P), len(layers), model.config.hidden_size), np.float32)
    ctx_len, cache, n_fwd = np.zeros(len(P), int), {}, 0
    with torch.no_grad():
        for n, x in enumerate(P):
            q = Q[x["id"]]
            s = q["samples"][x["ep"]]
            end = 0 if x["d"] == 1 else info_ends(s["segments"])[x["d"] - 2]
            assert end <= x["offset"]
            key = (x["id"], None) if end == 0 else (x["id"], x["ep"], end)
            if key not in cache:
                ids = q["prompt_ids"] + s["response_ids"][:end]
                hs = model(torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
                cache[key] = (torch.stack([hs[l][0, -1] for l in layers]).float().cpu().numpy(), len(ids))
                n_fwd += 1
            H[n], ctx_len[n] = cache[key]
    np.savez(f"{d0}/hidden_info.npz", layers=np.array(layers), H=H, ctx_len=ctx_len)
    meta = {"model": a.model, "model_path": path, "n_points": len(P), "n_forward": n_fwd, "layers": layers,
            "H_shape": list(H.shape), "wall_s": round(time.time() - t0, 1), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
            **git_meta()}
    json.dump(meta, open(f"{d0}/hidden_info_run.json", "w"), indent=2)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
