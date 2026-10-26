"""Precompute SAIMPS on the fixed S/M/L test sets, once (suggested by Hamta, 25 Oct 2026).

For every problem in test_sets_SML.pkl:
  - real costs = expected * (1 + 0.10 * u), with the saved noise draw u (same formula as
    Env.apply_fixed_noise), i.e. exactly the costs the agents pay in the final test;
  - SAIMPS without margin:  solve_with_reopt(expected, real)
  - SAIMPS with 10% margin: solve_with_reopt(expected, real, margin=0.10)
    (plans with the pure expected costs and a budget 10% tighter; violation on 100%).

Output: saimps_SML.pkl in the repo root (not in git):
  {"noise": 0.10, "margin": 0.10,
   "results": {problem_id: {"saimps": {...}, "saimps_margin": {...}}}}
Each result is the dict returned by solve_with_reopt: time_usage, energy_usage (real costs
per executed task), accuracy, violation, plan_infeasible.

Usage, from the repo root:
    python analysis/precompute_saimps.py
"""
import copy
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Combined_Reward.Pyomo_model import pyomo_solver as solver  # noqa: E402

NOISE = 0.10
MARGIN = 0.10


def real_costs(problem):
    """Same formula as Env.apply_fixed_noise."""
    data = problem["problem_data"]
    return {
        cost: {key: value * (1 + NOISE * problem["noise_u"][cost][key])
               for key, value in data[cost].items()}
        for cost in ("time_usage", "energy_usage")
    }


def main():
    with open(os.path.join(ROOT, "test_sets_SML.pkl"), "rb") as f:
        problems = pickle.load(f)

    results = {}
    t0 = time.time()
    for i, problem in enumerate(problems, start=1):
        expected = copy.deepcopy(problem["problem_data"])
        real = real_costs(problem)
        results[problem["id"]] = {
            "saimps": solver.solve_with_reopt(copy.deepcopy(expected), real),
            "saimps_margin": solver.solve_with_reopt(copy.deepcopy(expected), real, margin=MARGIN),
        }
        if i % 50 == 0:
            print(f"{i}/{len(problems)} problems ({time.time() - t0:.0f}s)", flush=True)

    out = os.path.join(ROOT, "saimps_SML.pkl")
    with open(out, "wb") as f:
        pickle.dump({"noise": NOISE, "margin": MARGIN, "results": results}, f)
    print(f"\nSaved {len(results)} problems to {out} ({time.time() - t0:.0f}s)\n")

    # Summary: same definitions as analysis/analyze_final.py
    print(f"{'set':5s}{'policy':16s}{'violations':>11s}{'no plan':>9s}{'acc (feas.)':>12s}"
          f"{'acc strict':>11s}{'time used':>11s}{'energy used':>12s}")
    for set_name in ("S", "M", "L", "all"):
        subset = [p for p in problems if set_name == "all" or p["set"] == set_name]
        for name in ("saimps", "saimps_margin"):
            res = [results[p["id"]][name] for p in subset]
            viol = np.array([r["violation"] for r in res])
            noplan = np.array([r.get("plan_infeasible", False) for r in res])
            acc = np.array([r["accuracy"] for r in res])
            tfrac = np.array([sum(r["time_usage"]) / p["problem_data"]["T"] for r, p in zip(res, subset)])
            efrac = np.array([sum(r["energy_usage"]) / p["problem_data"]["E"] for r, p in zip(res, subset)])
            ok = ~viol
            label = "SAIMPS" if name == "saimps" else "SAIMPS + 10%"
            print(f"{set_name:5s}{label:16s}{100 * viol.mean():10.1f}%{int(noplan.sum()):9d}"
                  f"{acc[ok].mean():12.4f}{np.where(viol, 0, acc).mean():11.4f}"
                  f"{100 * tfrac[ok].mean():10.1f}%{100 * efrac[ok].mean():11.1f}%")
    print("\n'no plan' = Pyomo found no plan within the 10% tighter budget (counted as violation).")
    print("Time/energy used: real costs / budget, averaged over each policy's own non-violated episodes.")


if __name__ == "__main__":
    main()
