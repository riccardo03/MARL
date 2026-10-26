"""Which observation values fall outside the declared observation_space bounds?

Builds the environment with exactly the env_config of <package>/__main__.py (only the lines up
to the env_config definition are executed, so no training starts), plays episodes with random
actions in training mode and on the fixed S/M/L test problems, and prints for every key of the
Dict observation: declared bounds, min/max actually seen, and how many observations were out.

Usage, from the repo root (CPU only, a few minutes):
    python analysis/check_obs_bounds.py Combined_Reward
    python analysis/check_obs_bounds.py Delayed_Reward
"""
import ast
import importlib
import sys
import time

import numpy as np
import os
sys.path.insert(0, os.getcwd())

pkg = sys.argv[1] if len(sys.argv) > 1 else "Combined_Reward"
N_TRAIN, N_TEST = 200, 300

# ---- env_config: run __main__.py only up to the end of the env_config assignment ----
src = open(f"{pkg}/__main__.py").read()
tree = ast.parse(src)
end = next(n.end_lineno for n in tree.body
           if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "env_config" for t in n.targets))
head = ast.Module(body=[n for n in tree.body if n.end_lineno <= end], type_ignores=[])
g = {"__name__": f"{pkg}.__obs_probe__", "__package__": pkg}
exec(compile(head, f"{pkg}/__main__.py", "exec"), g)
env_config = g["env_config"]

env_cls = getattr(importlib.import_module(f"{pkg}.Env"), "AgentSelectionEnv")
env = env_cls(env_config)
space = env.observation_space
stats = {k: {"min": np.inf, "max": -np.inf, "out": 0, "n": 0, "first_out": None} for k in space.spaces}


def record(obs, where):
    for k, sub in space.spaces.items():
        v = np.asarray(obs[k], dtype=float)
        s = stats[k]
        s["min"], s["max"], s["n"] = min(s["min"], v.min()), max(s["max"], v.max()), s["n"] + 1
        if np.any(v < sub.low - 1e-9) or np.any(v > sub.high + 1e-9):
            s["out"] += 1
            if s["first_out"] is None:
                s["first_out"] = f"{where}: value {np.round(v, 4).tolist()}"


def play(n, mode):
    rng = np.random.default_rng(0)
    for ep in range(n):
        obs, _ = env.reset(seed=int(rng.integers(1e9)) if ep == 0 else None)
        record(obs, f"{mode} ep{ep} reset")
        done, t = False, 0
        while not done:
            obs, _, term, trunc, _ = env.step(env.action_space.sample())
            t += 1
            record(obs, f"{mode} ep{ep} step{t}")
            done = term or trunc


t0 = time.time()
env.is_eval = False
play(N_TRAIN, "train")
print(f"training mode: {N_TRAIN} episodes done ({time.time() - t0:.0f}s)")
if getattr(env, "test_set", None) is not None:
    env.is_eval = True
    play(N_TEST, "test")
    print(f"test mode (fixed S/M/L problems): {N_TEST} episodes done ({time.time() - t0:.0f}s)")

print(f"\n{pkg}  -  observation keys (OUT = observations with a value outside the bounds)")
print(f"{'key':28s}{'declared low':>14s}{'declared high':>15s}{'seen min':>12s}{'seen max':>12s}{'OUT':>9s}")
for k, sub in space.spaces.items():
    s = stats[k]
    flag = "  <-- OUT OF BOUNDS" if s["out"] else ""
    print(f"{k:28s}{np.min(sub.low):14.4g}{np.max(sub.high):15.4g}{s['min']:12.4g}{s['max']:12.4g}"
          f"{s['out']:5d}/{s['n']}{flag}")
for k, s in stats.items():
    if s["first_out"]:
        print(f"first out-of-bounds for {k}: {s['first_out']}")

# ---- is the warning about values or about the dtype? ----
env.is_eval = False
obs, _ = env.reset()
print("\ndtypes returned:", {k: np.asarray(v).dtype.name for k, v in obs.items()})
print("dtypes declared:", {k: sub.dtype.name for k, sub in space.spaces.items()})
print("space.contains(obs) as returned:       ", space.contains(obs))
cast = {k: np.asarray(v, dtype=space[k].dtype) for k, v in obs.items()}
print("space.contains(obs) cast to float32:   ", space.contains(cast))
