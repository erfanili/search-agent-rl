"""verl.trainer.main_ppo with the layered weight sync (agent/layered_sync.py) installed in every Ray worker process.

  LAYERED_SYNC=1 python -m agent.main_ppo_ls <same Hydra overrides as verl.trainer.main_ppo>

Adds runtime_env["worker_process_setup_hook"] = "agent.layered_sync_hook.install" (and passes LAYERED_SYNC /
LAYERED_SYNC_LOG through env_vars) to the ray.init call of verl.trainer.main_ppo.run_ppo, then runs verl's main.
With LAYERED_SYNC unset or 0 nothing is added and this is verl's main_ppo.
"""
import os

import verl.trainer.main_ppo as main_ppo

_get_env = main_ppo.get_ppo_ray_runtime_env


def _runtime_env():
    env = _get_env()
    if os.environ.get("LAYERED_SYNC", "0") == "1":
        env = dict(env)
        env["env_vars"] = dict(env.get("env_vars", {}))
        for k in ("LAYERED_SYNC", "LAYERED_SYNC_LOG"):
            if k in os.environ:
                env["env_vars"][k] = os.environ[k]
        env["worker_process_setup_hook"] = "agent.layered_sync_hook.install"
    return env


main_ppo.get_ppo_ray_runtime_env = _runtime_env

if __name__ == "__main__":
    main_ppo.main()
