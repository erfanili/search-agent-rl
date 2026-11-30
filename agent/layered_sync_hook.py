"""Ray worker_process_setup_hook for the layered weight sync (set by agent/main_ppo_ls.py when LAYERED_SYNC=1).

Must not import torch / vllm / verl at hook time: the hook runs when a Ray worker process starts, before Ray sets
that actor's CUDA_VISIBLE_DEVICES, and importing vllm there initialises CUDA with every GPU visible (E011 Decision 5,
2026-11-29: "Duplicate GPU detected : rank 0 and rank 1 both on CUDA device" in ref_init_model). Instead this installs
a post-import hook: when verl.workers.sharding_manager.fsdp_vllm is first imported (inside the worker's
_build_rollout, after placement), its FSDPVLLMShardingManager is replaced by agent.layered_sync's subclass.
"""
import importlib.abc
import importlib.util
import os
import sys

TARGET = "verl.workers.sharding_manager.fsdp_vllm"


def _patch(module):
    from agent.layered_sync import LayeredFSDPVLLMShardingManager  # fsdp_vllm is already in sys.modules here

    module.FSDPVLLMShardingManager = LayeredFSDPVLLMShardingManager


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        sys.meta_path.remove(self)  # find the real spec without recursing, then wrap its loader
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader)
        return spec


def install():
    if os.environ.get("LAYERED_SYNC", "0") != "1":
        return
    if TARGET in sys.modules:
        _patch(sys.modules[TARGET])
    elif not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
