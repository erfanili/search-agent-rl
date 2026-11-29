"""Layer-by-layer FSDP -> vLLM weight sync (E011, Erfan 2026-11-29), enabled with LAYERED_SYNC=1.

verl 0.5.0's FSDPVLLMShardingManager.__enter__ moves the whole (offloaded) FSDP shard to the GPU, builds the sharded
state dict, then wakes vLLM's weights and calls load_weights, all-gathering one parameter at a time. With 7B on 24 GB
GPUs that OOMs (E011 Part C). This subclass reorders and splits the work:

  1. wake vLLM's weights (tags=["weights"]);
  2. for each FSDP unit (each decoder layer is one unit under verl's wrap policy; the root unit holds the
     embeddings, the final norm and lm_head): move that unit's flat-param shard to the GPU (if params are offloaded),
     all-gather its full parameters (FSDP.summon_full_params(unit, recurse=False, writeback=False)), call
     vLLM's model.load_weights() with that unit's (name, tensor) pairs, free them, move the shard back to the CPU;
  3. as verl: base_sync_done, empty_cache, wake vLLM's KV cache, swap RNG states.

Same tensors reach load_weights as in verl's path (full fp32 parameters, names with FSDP prefixes removed, passed
through verl's convert_weight_keys), only in per-unit batches; vLLM casts to bf16 in its weight loaders as before.
LoRA models (peft) and FSDP2 fall back to verl's __enter__ unchanged. __exit__ is verl's.

Installed into every Ray worker process by agent/main_ppo_ls.py (runtime_env worker_process_setup_hook ->
install()), which replaces verl.workers.sharding_manager.fsdp_vllm.FSDPVLLMShardingManager before the workers build
their rollout (fsdp_workers imports the class at call time). verl itself is not edited.

LAYERED_SYNC_LOG=<path>: append one JSON line per sync (rank, seconds, number of units / tensors, peak
torch.cuda.max_memory_allocated during the sync).
"""
import inspect
import json
import os
import time

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl.utils.device import get_device_id, get_device_name, get_torch_device
from verl.utils.fsdp_utils import fsdp_version
from verl.utils.model import convert_weight_keys
from verl.utils.profiler import simple_timer
from verl.workers.sharding_manager import fsdp_vllm
from verl.workers.sharding_manager.fsdp_vllm import FSDPVLLMShardingManager

_PFX = "_fsdp_wrapped_module."


def _clean(name):
    return name.replace(_PFX, "").replace("._fsdp_wrapped_module", "").strip(".")


def _handle_to(handle, device):
    """Move one FSDP1 flat-param shard (verl's load/offload_fsdp_model_to_gpu/cpu, for a single handle)."""
    if handle is None or handle._offload_params:
        return
    flat_param = handle.flat_param
    handle.flat_param_to(device, non_blocking=True)
    flat_param._local_shard = flat_param.data


def fsdp_units(root):
    """[(clean prefix, FSDP unit)] for every FSDP1 unit under root (root included, prefix '')."""
    out = []
    for name, m in root.named_modules():
        if isinstance(m, FSDP):
            out.append(("" if m is root else _clean(name), m))
    return out


def unit_params(prefix, unit):
    """{full HF name: full tensor} of the unit's own parameters; call inside summon_full_params(unit, recurse=False)."""
    out = {}
    for n, p in unit.named_parameters():
        if "_flat_param" in n:  # a nested unit's (still sharded) flat parameter
            continue
        n = _clean(n)
        out[f"{prefix}.{n}" if prefix else n] = p
    return out


def layered_load(manager, model_runner_model, stats=None):
    """Steps 2 of the module docstring. Returns (n_units, n_tensors)."""
    root = manager.module
    from torch.distributed.fsdp._runtime_utils import _lazy_init

    _lazy_init(root, root)
    gpu = torch.device(f"{get_device_name()}:{get_device_id()}")
    hf_model = getattr(root, "_fsdp_wrapped_module", root)
    fsdp_vllm.patch_vllm_moe_model_weight_loader(model_runner_model)
    n_units = n_tensors = 0
    for prefix, unit in fsdp_units(root):
        handle = unit._handle
        if handle is None:
            continue
        if manager.offload_param:
            _handle_to(handle, gpu)
        with FSDP.summon_full_params(unit, recurse=False, writeback=False):
            params = convert_weight_keys(unit_params(prefix, unit), hf_model)
            model_runner_model.load_weights(((k, v) for k, v in params.items()))
            n_tensors += len(params)
            del params
        if manager.offload_param:
            _handle_to(handle, torch.device("cpu"))
        n_units += 1
    return n_units, n_tensors


class LayeredFSDPVLLMShardingManager(FSDPVLLMShardingManager):
    def __enter__(self):
        peft_model = getattr(self.module, "_fsdp_wrapped_module", self.module)
        if os.environ.get("LAYERED_SYNC", "0") != "1" or hasattr(peft_model, "peft_config") or fsdp_version(self.module) != 1:
            return super().__enter__()
        self.timing = {}
        t0 = time.time()
        get_torch_device().reset_peak_memory_stats()
        with simple_timer("reshard", self.timing):
            get_torch_device().empty_cache()
            if self.rollout_config.free_cache_engine:
                if "tags" in inspect.signature(self.inference_engine.wake_up).parameters:
                    self.inference_engine.wake_up(tags=["weights"])
                else:
                    self.inference_engine.wake_up()
            n_units, n_tensors = layered_load(self, self.model_runner.model)
            self.base_sync_done = True
            get_torch_device().empty_cache()
            if self.rollout_config.free_cache_engine and "tags" in inspect.signature(self.inference_engine.wake_up).parameters:
                self.inference_engine.wake_up(tags=["kv_cache"])
            if self.device_mesh is not None:
                self.torch_random_states = get_torch_device().get_rng_state()
                get_torch_device().set_rng_state(self.gen_random_states)
        path = os.environ.get("LAYERED_SYNC_LOG")
        if path:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            with open(path, "a") as f:
                f.write(json.dumps({"t": round(time.time(), 3), "rank": rank, "sync_s": round(time.time() - t0, 3), "units": n_units,
                                    "tensors": n_tensors, "max_allocated_gib": round(get_torch_device().max_memory_allocated() / 2**30, 3)}) + "\n")


def install():
    """Ray worker_process_setup_hook: swap verl's sharding manager class when LAYERED_SYNC=1."""
    if os.environ.get("LAYERED_SYNC", "0") == "1":
        fsdp_vllm.FSDPVLLMShardingManager = LayeredFSDPVLLMShardingManager
