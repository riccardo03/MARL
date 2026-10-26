"""Analysis of the final runs (Delayed vs Combined, 5 seeds each) on the fixed S/M/L test sets.

Reads the last evaluation of each run (evaluations.json -> custom_metrics, one value per
test episode) and prints:

  Table 1  SAIMPS consumption: fraction of the time / energy budget actually used
           (real, noisy costs) by the agent, SAIMPS and SAIMPS with 10% margin.
  Table 2  Accuracy and violation rate on Test S / M / L / all, as Table 3 of the thesis.

Definitions (per episode):
  violation          1 if the time or energy budget was exceeded
  accuracy (feas.)   final minimum accuracy, averaged over non-violated episodes only
  accuracy (strict)  final minimum accuracy, with violated episodes counted as 0
  budget fraction    real consumption / budget (1.0 = whole budget). Averaged over
                     non-violated episodes (on violated ones the totals are partial).
Each number is computed per seed, then mean ± std over the 5 seeds.

Usage, from the repo root:
    python analysis/analyze_final.py            (logs ~/logs/final_<package>_seed*.txt)
Writes analysis/final_results.csv as well.
"""
import csv
import glob
import json
import os
import pickle
import re
import sys

import numpy as np

LOG_PATTERN = os.path.expanduser("~/logs/final_{pkg}_seed*.txt")
PRECOMPUTED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saimps_SML.pkl")
PACKAGES = ["delayed", "combined"]
SETS = {"S": (1, 9), "M": (10, 17), "L": (18, 25), "all": (1, 25)}


def load_run(log_path):
    text = open(log_path).read()
    m = re.search(r"output directory: (\S+)", text)
    if not m:
        sys.exit(f"No output directory in {log_path}")
    ev = json.load(open(os.path.join(m.group(1), "evaluations.json")))["evaluations"][-1]
    cm = ev["custom_metrics"]
    run = {k: np.asarray(v, dtype=float) for k, v in cm.items() if isinstance(v, list)}
    n = len(run["test_problem_id"])
    if n != 300 or len(set(run["test_problem_id"])) != 300:
        print(f"WARNING {log_path}: {n} test episodes, "
              f"{len(set(run['test_problem_id']))} distinct problems (expected 300)")
    # sort by problem id so that runs can be compared episode by episode
    order = np.argsort(run["test_problem_id"])
    run = {k: v[order] for k, v in run.items()}
    return apply_precomputed_margin(run)


def apply_precomputed_margin(run):
    """If saimps_SML.pkl (analysis/precompute_saimps.py) is in the repo root, replace the
    SAIMPS + margin results logged by the run with the precomputed ones (margin as a 10%
    tighter budget). Plain SAIMPS is checked against the run: it must be identical."""
    if not os.path.exists(PRECOMPUTED):
        return run
    with open(PRECOMPUTED, "rb") as f:
        results = pickle.load(f)["results"]
    ids = run["test_problem_id"].astype(int)
    plain = np.array([results[i]["saimps"]["accuracy"] for i in ids])
    if np.abs(plain - run["pyomo_accuracy"]).max() > 1e-9:
        sys.exit("saimps_SML.pkl does not match the run (plain SAIMPS differs)")
    T = run["total_time_cost"] / run["time_budget_frac"]     # budgets of each problem
    E = run["total_energy_cost"] / run["energy_budget_frac"]  # (the agent always pays >= 1 task)
    margin = [results[i]["saimps_margin"] for i in ids]
    run["pyomo_margin_accuracy"] = np.array([r["accuracy"] for r in margin])
    run["pyomo_margin_violation"] = np.array([float(r["violation"]) for r in margin])
    run["pyomo_margin_plan_infeasible"] = np.array([float(r["plan_infeasible"]) for r in margin])
    run["pyomo_margin_time_frac"] = np.array([sum(r["time_usage"]) for r in margin]) / T
    run["pyomo_margin_energy_frac"] = np.array([sum(r["energy_usage"]) for r in margin]) / E
    return run


def policies(run):
    """(name, accuracy, violation, time_frac, energy_frac) for the three decision makers."""
    return [
        ("agent", run["final_min_accuracy"], run["violation"],
         run["time_budget_frac"], run["energy_budget_frac"]),
        ("SAIMPS", run["pyomo_accuracy"], run["pyomo_violation"],
         run["pyomo_time_frac"], run["pyomo_energy_frac"]),
        ("SAIMPS+10%", run["pyomo_margin_accuracy"], run["pyomo_margin_violation"],
         run["pyomo_margin_time_frac"], run["pyomo_margin_energy_frac"]),
    ]


def stats(acc, viol, tfrac, efrac, mask):
    a, v, t, e = acc[mask], viol[mask] > 0.5, tfrac[mask], efrac[mask]
    ok = ~v
    return {
        "violation": v.mean(),
        "acc_feasible": a[ok].mean() if ok.any() else np.nan,
        "acc_strict": np.where(v, 0.0, a).mean(),
        "time_frac": t[ok].mean() if ok.any() else np.nan,
        "energy_frac": e[ok].mean() if ok.any() else np.nan,
    }


def fmt(values, pct=False):
    values = np.asarray(values, dtype=float)
    m, s = np.nanmean(values), np.nanstd(values)
    return f"{100*m:5.1f}% ±{100*s:4.1f}" if pct else f"{m:.4f} ±{s:.4f}"


def main():
    runs = {}
    for pkg in PACKAGES:
        logs = sorted(glob.glob(LOG_PATTERN.format(pkg=pkg)))
        if not logs:
            sys.exit(f"No logs found for {pkg}")
        runs[pkg] = [load_run(p) for p in logs]
        print(f"{pkg}: {len(logs)} runs")

    # Sanity check: SAIMPS is deterministic and sees the same problems and noise in
    # every run, so its results must be identical across all runs.
    ref = runs[PACKAGES[0]][0]
    diff = max(np.abs(r["pyomo_accuracy"] - ref["pyomo_accuracy"]).max()
               for pkg in PACKAGES for r in runs[pkg])
    print(f"Check: max difference of SAIMPS accuracy across runs = {diff:.2e} "
          f"({'OK, same test for everyone' if diff < 1e-9 else 'WARNING: tests differ'})\n")

    rows = []
    for pkg in PACKAGES:
        for seed_idx, run in enumerate(runs[pkg], start=1):
            for set_name, (lo, hi) in SETS.items():
                mask = (run["num_tasks"] >= lo) & (run["num_tasks"] <= hi)
                for name, *arrays in policies(run):
                    rows.append({"package": pkg, "seed": seed_idx, "set": set_name,
                                 "policy": name, **stats(*arrays, mask)})

    def collect(pkg, set_name, policy, key):
        return [r[key] for r in rows
                if r["package"] == pkg and r["set"] == set_name and r["policy"] == policy]

    # ---- Table 1: budget consumption ----
    print("TABLE 1 - Budget actually used (real costs), non-violated episodes, all 300 problems")
    print(f"{'package':10s}{'policy':12s}{'time used':>18s}{'energy used':>18s}{'violations':>16s}")
    for pkg in PACKAGES:
        for policy in ["agent", "SAIMPS", "SAIMPS+10%"]:
            print(f"{pkg:10s}{policy:12s}"
                  f"{fmt(collect(pkg, 'all', policy, 'time_frac'), True):>18s}"
                  f"{fmt(collect(pkg, 'all', policy, 'energy_frac'), True):>18s}"
                  f"{fmt(collect(pkg, 'all', policy, 'violation'), True):>16s}")
    print("(SAIMPS rows are the same in both packages: same problems, same noise.)")
    if os.path.exists(PRECOMPUTED):
        noplan = runs[PACKAGES[0]][0]["pyomo_margin_plan_infeasible"]
        print(f"SAIMPS+10% from {os.path.basename(PRECOMPUTED)} (margin as a tighter budget): "
              f"{int(noplan.sum())} of {len(noplan)} problems with no feasible plan (counted as violations)")
    print()

    # ---- Table 2: S / M / L ----
    print("TABLE 2 - Accuracy (non-violated episodes) and violation rate, mean ± std over seeds")
    header = f"{'model':22s}" + "".join(f"{'Test ' + s:>28s}" for s in SETS)
    print(header)
    print(f"{'':22s}" + "".join(f"{'accuracy':>16s}{'violation':>12s}" for _ in SETS))
    lines = [("Delayed (RL agent)", "delayed", "agent"),
             ("Combined (RL agent)", "combined", "agent"),
             ("SAIMPS", "delayed", "SAIMPS"),
             ("SAIMPS + 10% margin", "delayed", "SAIMPS+10%")]
    for label, pkg, policy in lines:
        cells = ""
        for s in SETS:
            acc = np.nanmean(collect(pkg, s, policy, "acc_feasible"))
            vio = np.nanmean(collect(pkg, s, policy, "violation"))
            cells += f"{acc:16.4f}{100*vio:11.1f}%"
        print(f"{label:22s}{cells}")

    print("\nStrict accuracy (violations count as 0):")
    for label, pkg, policy in lines:
        print(f"{label:22s}" + "".join(
            f"{np.nanmean(collect(pkg, s, policy, 'acc_strict')):28.4f}" for s in SETS))

    # ---- Table 3: budget used on the SAME episodes for all three policies ----
    # Table 1 averages each policy over its own non-violated episodes, so the subsets differ
    # (SAIMPS drops its 11% violated episodes, which are likely the most expensive ones).
    print("\nTABLE 3 - Budget used on episodes where agent, SAIMPS and SAIMPS+10% are ALL feasible")
    print(f"{'package':10s}{'policy':12s}{'time used':>18s}{'energy used':>18s}{'episodes/seed':>15s}")
    for pkg in PACKAGES:
        per_policy = {}
        counts = []
        for run in runs[pkg]:
            pols = policies(run)
            common = np.ones(len(run["num_tasks"]), dtype=bool)
            for _, _, viol, _, _ in pols:
                common &= viol < 0.5
            counts.append(common.sum())
            for name, _, _, tfrac, efrac in pols:
                per_policy.setdefault(name, []).append((tfrac[common].mean(), efrac[common].mean()))
        for name, vals in per_policy.items():
            vals = np.array(vals)
            print(f"{pkg:10s}{name:12s}{fmt(vals[:, 0], True):>18s}{fmt(vals[:, 1], True):>18s}"
                  f"{np.mean(counts):15.0f}")

    # ---- Table 4: violations per seed (how stable are the S/M/L differences?) ----
    print("\nTABLE 4 - Number of violated episodes per seed (out of 100 per set)")
    for pkg in PACKAGES:
        for set_name in ["S", "M", "L"]:
            lo, hi = SETS[set_name]
            per_seed = [int(((run["num_tasks"] >= lo) & (run["num_tasks"] <= hi)
                             & (run["violation"] > 0.5)).sum()) for run in runs[pkg]]
            print(f"{pkg:10s} Test {set_name}: {per_seed}  total {sum(per_seed)}/500")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_results.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nPer-seed values saved to {out}")


if __name__ == "__main__":
    main()
