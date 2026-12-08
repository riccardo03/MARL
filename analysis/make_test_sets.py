"""Generate the fixed test sets S / M / L (as in Cignoli's thesis, Section 6.3).
Test S: 100 problems with 1-9 tasks; Test M: 10-17 tasks; Test L: 18-25 tasks.
Each problem stores the expected costs (problem_data, max_tasks stays 17) and
one noise draw u in [-1, 1] per (combination, task): real = expected * (1 + noise * u).
Usage, from the repo root: python analysis/make_test_sets.py -> test_sets_SML.pkl
Validation set for hyperparameter search (same sizes, other problems):
    python analysis/make_test_sets.py --seed 7 --out validation_sets_SML.pkl
"""
import argparse
import os
import pickle
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Combined_Reward.generator import Generator  # noqa: E402

SETS = {"S": (1, 9), "M": (10, 17), "L": (18, 25)}
N_PER_SET = 100
SEED = 2026  # fixed: never change it, or the test problems change


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default="test_sets_SML.pkl")
    args = parser.parse_args()
    generator = Generator(seed=args.seed)
    size_rng = random.Random(args.seed + 1)
    noise_rng = np.random.default_rng(args.seed + 2)
    problems = []
    for set_name, (low, high) in SETS.items():
        for _ in range(N_PER_SET):
            num_tasks = size_rng.randint(low, high)
            data = generator.generate_data(num_tasks=num_tasks)
            noise_u = {
                cost: {key: float(noise_rng.uniform(-1.0, 1.0)) for key in data[cost]}
                for cost in ("time_usage", "energy_usage")
            }
            problems.append({"id": len(problems), "set": set_name,
                             "num_tasks": num_tasks, "problem_data": data,
                             "noise_u": noise_u})
    out = os.path.join(ROOT, args.out)
    with open(out, "wb") as f:
        pickle.dump(problems, f)
    print(f"Saved {len(problems)} problems to {out}")
    for set_name in SETS:
        sizes = [p["num_tasks"] for p in problems if p["set"] == set_name]
        print(f"  Test {set_name}: {len(sizes)} problems, tasks {min(sizes)}-{max(sizes)}, "
              f"mean {np.mean(sizes):.1f}")


if __name__ == "__main__":
    main()
