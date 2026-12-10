"""Precompute the Pyomo (SAIMPS) reference of the fixed test problems, once.

Every problem goes through the evaluation path of AgentSelectionEnv (reset in
evaluation mode, saved noise draw) and its reference is solved with
`AgentSelectionEnv.pyomo_reference_solution`, i.e. exactly what an
evaluation episode computes. Each solution is stored under a fingerprint of
the problem, noise draw, noise factor, margin and solver source
(Combined_Reward/Pyomo_model/reference_cache.py): the environments use an
entry only if all of them are unchanged.

If saimps_SML.pkl exists, the results are compared with it (report only).

Usage, from the repo root:
    python analysis/precompute_pyomo_cache.py [--workers 16]
        [--test-set test_sets_SML.pkl] [--out pyomo_cache_SML.pkl]
"""
import argparse
import multiprocessing as mp
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Combined_Reward.Env import AgentSelectionEnv  # noqa: E402
from Combined_Reward.Env import solver  # noqa: E402
from Combined_Reward.generator import Generator  # noqa: E402
from Combined_Reward.Pyomo_model import reference_cache  # noqa: E402
from MultiCluster.config import CLUSTER_ENV_CONFIG  # noqa: E402

_ENV = None


def _env(test_set_path):
    global _ENV
    if _ENV is None:
        _ENV = AgentSelectionEnv({
            **CLUSTER_ENV_CONFIG,
            "test_set_path": test_set_path,
            "pyomo_cache_path": None,  # always solve here
            "seed": 0,
            "data": Generator(seed=0).generate_data(),
        })
        _ENV.is_eval = True
    return _ENV


def solve(task):
    test_set_path, index, margin = task
    env = _env(test_set_path)
    env.test_index = index
    env.reset()
    problem = env.test_problem
    key = reference_cache.fingerprint(problem, env.noise_factor, margin, solver)
    return problem["id"], margin, key, env.pyomo_reference_solution(margin)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-set", default=os.path.join(ROOT, "test_sets_SML.pkl"))
    parser.add_argument("--out", default=os.path.join(ROOT, "pyomo_cache_SML.pkl"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with open(args.test_set, "rb") as f:
        n_problems = len(pickle.load(f))
    margins = sorted({0.0, float(CLUSTER_ENV_CONFIG["pyomo_margin"])})
    tasks = [(args.test_set, i, m) for i in range(n_problems) for m in margins]

    t0 = time.time()
    solutions, by_id = {}, {}
    with mp.Pool(args.workers) as pool:
        for done, (pid, margin, key, sol) in enumerate(
            pool.imap_unordered(solve, tasks), start=1
        ):
            solutions[key] = sol
            by_id[(pid, margin)] = sol
            if done % 50 == 0:
                print(f"{done}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)

    with open(args.out, "wb") as f:
        pickle.dump({
            "test_set": os.path.abspath(args.test_set),
            "noise_factor": CLUSTER_ENV_CONFIG["noise_factor"],
            "margins": margins,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "solutions": solutions,
        }, f)
    print(f"Saved {len(solutions)} solutions to {args.out} "
          f"({time.time() - t0:.0f}s)")

    old_path = os.path.join(ROOT, "saimps_SML.pkl")
    if os.path.exists(old_path):
        with open(old_path, "rb") as f:
            old = pickle.load(f)
        mismatches = []
        for (pid, margin), sol in by_id.items():
            name = "saimps" if margin == 0.0 else (
                "saimps_margin" if margin == old.get("margin") else None)
            ref = old["results"].get(pid, {}).get(name) if name else None
            if ref is None:
                continue
            same = all(
                np.allclose(np.asarray(sol[k], float), np.asarray(ref[k], float))
                for k in ("accuracy", "violation", "time_usage", "energy_usage")
            )
            if not same:
                mismatches.append(pid)
        print(f"Comparison with saimps_SML.pkl (noise {old.get('noise')}): "
              f"{len(mismatches)} of {len(by_id)} references differ"
              + (f", problems {sorted(mismatches)[:20]}" if mismatches else ""))


if __name__ == "__main__":
    main()
