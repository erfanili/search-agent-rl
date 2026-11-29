"""E011 Decision 4: correctness and memory of the layered weight sync vs verl's sync, on Qwen2.5-3B-Instruct.

  CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node 4 -m agent.layered_sync_test --mode old --tp 4 --out DIR
  (mode: old = verl's FSDPVLLMShardingManager.__enter__; layered = agent.layered_sync with LAYERED_SYNC=1)

Per rank, as in verl's actor/rollout worker (fsdp_workers.py, strategy fsdp): HF model in fp32, FSDP1 with verl's wrap
policy (one unit per decoder layer), FULL_SHARD over the 4 ranks, MixedPrecision(bf16 / fp32 / fp32),
use_orig_params=False, params offloaded to CPU with verl's offload_fsdp_model_to_cpu (param_offload=True). vLLM: LLM
with external_launcher, TP = --tp, load_format dummy (random weights, so any parameter the sync skips differs),
enforce_eager, sleep mode, gpu_memory_utilization 0.4, put to sleep (level 1) after init as verl does. Rollout device
mesh (dp, infer_tp) as verl. Then one sync (sharding manager __enter__), measured, and while vLLM is awake:
  - checksum of every vLLM parameter (this rank's TP shard): sha256 of the bf16 bytes, float64 sum and sum of squares;
  - greedy generation (temperature 0, 64 new tokens, logprobs=0) on 10 fixed chat prompts: token ids and log-probs;
  - TP=1 only (each rank holds full weights): rank 0 compares every vLLM parameter with the trainer's full weights
    (FSDP FULL_STATE_DICT, cast to bf16; q/k/v concatenated for qkv_proj, gate/up for gate_up_proj): exact equality.
Memory during the sync: device used memory (total - free from cudaMemGetInfo, sampled every 2 ms in a thread; this
includes vLLM's allocator) before, peak and after; torch max_memory_allocated (PyTorch allocator only).
Output: <out>/<mode>_tp<tp>_rank<r>.json
"""
import argparse, hashlib, json, os, threading, time

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.api import FullStateDictConfig, StateDictType

PROMPTS = ["Who wrote the novel Pride and Prejudice?", "What is the capital city of Australia?", "Explain photosynthesis in one sentence.",
           "Which river flows through Cairo?", "Who was the first person to walk on the Moon?", "What is 17 multiplied by 23?",
           "Name the largest planet in the Solar System.", "In which year did the Berlin Wall fall?",
           "What language is spoken in Brazil?", "Who painted the Mona Lisa?"]


class PeakSampler:
    def __init__(self, dev):
        self.dev, self.peak, self.stop = dev, 0, False

    def __enter__(self):
        self.base = self.used()
        self.th = threading.Thread(target=self.run, daemon=True); self.th.start()
        return self

    def used(self):
        free, total = torch.cuda.mem_get_info(self.dev)
        return total - free

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, self.used()); time.sleep(0.002)

    def __exit__(self, *a):
        self.stop = True; self.th.join(); self.after = self.used()


def checksums(model):
    out = {}
    for n, p in model.named_parameters():
        t = p.detach().to("cpu").contiguous()
        out[n] = [hashlib.sha256(t.view(torch.int16).numpy().tobytes() if t.dtype == torch.bfloat16 else t.numpy().tobytes()).hexdigest(),
                  float(t.double().sum()), float((t.double() ** 2).sum()), list(t.shape), str(t.dtype)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["old", "layered"], required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--vllm-mem", type=float, default=0.4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["LAYERED_SYNC"] = "1" if a.mode == "layered" else "0"
    from verl.utils.distributed import initialize_global_process_group
    local_rank, rank, world = initialize_global_process_group()
    dev = torch.cuda.current_device()
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from verl.utils.fsdp_utils import get_fsdp_wrap_policy, offload_fsdp_model_to_cpu
    from verl.workers.fsdp_workers import get_sharding_strategy
    path = snapshot_download(a.model)
    tok = AutoTokenizer.from_pretrained(path)
    hf_cfg = AutoConfig.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
    mesh = init_device_mesh("cuda", mesh_shape=(world,), mesh_dim_names=["fsdp"])
    fsdp = FSDP(model, cpu_offload=None, auto_wrap_policy=get_fsdp_wrap_policy(module=model, config=None, is_lora=False),
                device_id=dev, sharding_strategy=get_sharding_strategy(mesh),
                mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32),
                sync_module_states=False, device_mesh=mesh, use_orig_params=False)
    offload_fsdp_model_to_cpu(fsdp)
    torch.cuda.empty_cache()

    from omegaconf import OmegaConf
    from verl.third_party.vllm import LLM
    from vllm import SamplingParams
    llm = LLM(model=path, enable_sleep_mode=True, tensor_parallel_size=a.tp, distributed_executor_backend="external_launcher",
              dtype="bfloat16", enforce_eager=True, gpu_memory_utilization=a.vllm_mem, disable_custom_all_reduce=True,
              skip_tokenizer_init=False, max_model_len=2048, load_format="dummy", disable_log_stats=True,
              max_num_batched_tokens=8192, enable_chunked_prefill=True, enable_prefix_caching=False, seed=0)
    llm.sleep(level=1)
    rmesh = init_device_mesh("cuda", mesh_shape=(world // a.tp, a.tp), mesh_dim_names=["dp", "infer_tp"])
    rcfg = OmegaConf.create({"free_cache_engine": True})
    if a.mode == "layered":
        from agent.layered_sync import LayeredFSDPVLLMShardingManager as M
    else:
        from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager as M
    sm = M(module=fsdp, inference_engine=llm, model_config=hf_cfg, rollout_config=rcfg, full_params=False, device_mesh=rmesh,
           offload_param=True, load_format="dummy_dtensor", layered_summon=False)
    torch.cuda.synchronize(); dist.barrier()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with PeakSampler(dev) as ps:
        sm.__enter__()
        torch.cuda.synchronize()
    sync_s = time.time() - t0
    res = {"mode": a.mode, "tp": a.tp, "rank": rank, "world": world, "model": a.model, "sync_s": round(sync_s, 3),
           "mem_mib": {"before": ps.base >> 20, "peak": ps.peak >> 20, "after": ps.after >> 20,
                       "torch_max_allocated": torch.cuda.max_memory_allocated() >> 20},
           "verl_timing": getattr(sm, "timing", {})}
    vmodel = sm.model_runner.model
    res["checksums"] = checksums(vmodel)
    prompts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in PROMPTS]
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=64, logprobs=0, seed=0), use_tqdm=False)
    res["gen"] = [{"token_ids": list(o.outputs[0].token_ids),
                   "logprobs": [float(lp[t].logprob) for t, lp in zip(o.outputs[0].token_ids, o.outputs[0].logprobs)],
                   "text": o.outputs[0].text} for o in outs]
    if a.tp == 1:
        from verl.utils.fsdp_utils import load_fsdp_model_to_gpu
        load_fsdp_model_to_gpu(fsdp)
        with FSDP.state_dict_type(fsdp, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
            full = fsdp.state_dict()
        offload_fsdp_model_to_cpu(fsdp)
        if rank == 0:
            full = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in full.items()}
            V = {n: p.detach().cpu() for n, p in vmodel.named_parameters()}
            cmp, bad = {}, []
            for n, v in V.items():
                if ".qkv_proj." in n:
                    s = n.replace("qkv_proj", "{}")
                    exp = torch.cat([full[s.format(x)] for x in ("q_proj", "k_proj", "v_proj")], 0)
                elif ".gate_up_proj." in n:
                    s = n.replace("gate_up_proj", "{}")
                    exp = torch.cat([full[s.format(x)] for x in ("gate_proj", "up_proj")], 0)
                else:
                    exp = full.get(n)
                if exp is None:
                    bad.append([n, "no trainer weight"]); continue
                exp = exp.to(torch.bfloat16)
                if exp.shape != v.shape:
                    bad.append([n, f"shape {list(v.shape)} vs {list(exp.shape)}"]); continue
                eq = bool(torch.equal(exp, v))
                cmp[n] = eq
                if not eq:
                    bad.append([n, f"max abs diff {float((exp.float() - v.float()).abs().max()):.3e}"])
            used = set()
            for n in V:
                for x in ("q_proj", "k_proj", "v_proj"):
                    if ".qkv_proj." in n: used.add(n.replace("qkv_proj", x))
                for x in ("gate_proj", "up_proj"):
                    if ".gate_up_proj." in n: used.add(n.replace("gate_up_proj", x))
                used.add(n)
            res["trainer_vs_vllm"] = {"n_vllm_params": len(V), "n_equal": sum(cmp.values()), "mismatches": bad,
                                      "trainer_weights_not_in_vllm": sorted(k for k in full if k not in used)}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(f"{a.out}/{a.mode}_tp{a.tp}_rank{rank}.json", "w"))
    if rank == 0:
        print(json.dumps({k: res[k] for k in ("mode", "tp", "sync_s", "mem_mib")}), flush=True)
        if "trainer_vs_vllm" in res:
            t = res["trainer_vs_vllm"]; print(json.dumps({"n_vllm_params": t["n_vllm_params"], "n_equal": t["n_equal"], "n_mismatch": len(t["mismatches"])}))
    sm.__exit__(None, None, None)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
