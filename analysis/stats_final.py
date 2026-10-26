"""Statistical tests on the final runs (Delayed vs Combined vs SAIMPS) on the fixed S/M/L test sets.

Uses the same data as analyze_final.py: the last evaluation of each run (one value per test
problem, 300 problems, sorted by problem id so the methods can be compared problem by problem).

Two sources of randomness:
  - the training seed  -> 5 independently trained agents per package
  - the test problems  -> 100 problems per set, the same for every method (paired design)
SAIMPS and SAIMPS+10% are deterministic: one value per problem, no seed variability.

For every comparison "A - B" on a metric and a subset of problems it prints:
  diff       mean difference (A - B)
  95% CI     two-level bootstrap: resample seeds (within each agent) AND problems (shared by both
             methods, so the pairing is kept). This is the main result: it accounts for both
             sources of randomness.
  p_boot     two-sided bootstrap p-value (how often the resampled difference crosses 0)
  p_seed     exact permutation test on the 5 vs 5 per-seed values (Delayed vs Combined only);
             with 5 seeds the smallest possible two-sided p is 2/252 = 0.008
  p_prob     paired sign-flip permutation test over problems (each problem averaged over seeds);
             answers "on these 5 trained agents, is the difference real across problems?"
  p_holm     p_boot after Holm correction for the number of comparisons in the table

Metrics (per episode): violation (0/1), strict accuracy (violated episode counts as 0).

Usage, from the repo root (CPU only, a few seconds):
    python analysis/stats_final.py
"""
import glob
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_final import LOG_PATTERN, load_run  # noqa: E402

SUBSETS = {"S": (1, 9), "M": (10, 17), "S+M": (1, 17), "L": (18, 25), "all": (1, 25)}
B = 10000
rng = np.random.default_rng(0)


def metric_matrix(runs, source, metric):
    """Array (n_seeds, n_problems) of per-episode values for one method."""
    out = []
    for run in runs:
        if source == "agent":
            acc, viol = run["final_min_accuracy"], run["violation"] > 0.5
        elif source == "SAIMPS":
            acc, viol = run["pyomo_accuracy"], run["pyomo_violation"] > 0.5
        else:
            acc, viol = run["pyomo_margin_accuracy"], run["pyomo_margin_violation"] > 0.5
        out.append(viol.astype(float) if metric == "violation" else np.where(viol, 0.0, acc))
        if source != "agent":  # deterministic: one row is enough
            break
    return np.array(out)


def boot(XA, XB):
    """Two-level bootstrap of mean(XA) - mean(XB). Problems resampled jointly (paired)."""
    n = XA.shape[1]
    diffs = np.empty(B)
    for b in range(B):
        p = rng.integers(0, n, n)
        sa = rng.integers(0, XA.shape[0], XA.shape[0])
        sb = rng.integers(0, XB.shape[0], XB.shape[0])
        diffs[b] = XA[np.ix_(sa, p)].mean() - XB[np.ix_(sb, p)].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return lo, hi, p_two


def p_seed(XA, XB):
    """Exact permutation test on per-seed means (independent groups)."""
    if XA.shape[0] < 2 or XB.shape[0] < 2:
        return np.nan
    a, b = XA.mean(1), XB.mean(1)
    pooled, k = np.concatenate([a, b]), len(a)
    obs = abs(a.mean() - b.mean())
    count = total = 0
    for idx in itertools.combinations(range(len(pooled)), k):
        mask = np.zeros(len(pooled), bool)
        mask[list(idx)] = True
        count += abs(pooled[mask].mean() - pooled[~mask].mean()) >= obs - 1e-12
        total += 1
    return count / total


def p_prob(XA, XB):
    """Paired sign-flip permutation test over problems (seed-averaged)."""
    d = XA.mean(0) - XB.mean(0)
    obs = abs(d.mean())
    signs = rng.choice([-1, 1], size=(B, len(d)))
    return ((np.abs((signs * d).mean(1)) >= obs - 1e-12).sum() + 1) / (B + 1)


def holm(pvals):
    order = np.argsort(pvals)
    m, adj, running = len(pvals), np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


COMPARISONS = [
    # (label, (pkgA, sourceA), (pkgB, sourceB), metric, subset)
    ("Delayed - Combined", ("delayed", "agent"), ("combined", "agent"), "acc_strict", "S+M"),
    ("Delayed - Combined", ("delayed", "agent"), ("combined", "agent"), "acc_strict", "L"),
    ("Delayed - Combined", ("delayed", "agent"), ("combined", "agent"), "acc_strict", "all"),
    ("Delayed - Combined", ("delayed", "agent"), ("combined", "agent"), "violation", "S"),
    ("Delayed - Combined", ("delayed", "agent"), ("combined", "agent"), "violation", "M"),
    ("Delayed - Combined", ("delayed", "agent"), ("combined", "agent"), "violation", "L"),
    ("Delayed - Combined", ("delayed", "agent"), ("combined", "agent"), "violation", "all"),
    ("Delayed - SAIMPS", ("delayed", "agent"), ("delayed", "SAIMPS"), "acc_strict", "all"),
    ("Combined - SAIMPS", ("combined", "agent"), ("delayed", "SAIMPS"), "acc_strict", "all"),
    ("Delayed - SAIMPS+10%", ("delayed", "agent"), ("delayed", "SAIMPS+10%"), "acc_strict", "all"),
    ("Combined - SAIMPS+10%", ("combined", "agent"), ("delayed", "SAIMPS+10%"), "acc_strict", "all"),
    ("Delayed - SAIMPS", ("delayed", "agent"), ("delayed", "SAIMPS"), "violation", "all"),
    ("Combined - SAIMPS", ("combined", "agent"), ("delayed", "SAIMPS"), "violation", "all"),
    ("Delayed - SAIMPS+10%", ("delayed", "agent"), ("delayed", "SAIMPS+10%"), "violation", "all"),
    ("Combined - SAIMPS+10%", ("combined", "agent"), ("delayed", "SAIMPS+10%"), "violation", "all"),
]


def main():
    runs = {}
    for pkg in ["delayed", "combined"]:
        logs = sorted(glob.glob(LOG_PATTERN.format(pkg=pkg)))
        if not logs:
            sys.exit(f"No logs found for {pkg}")
        runs[pkg] = [load_run(p) for p in logs]
    num_tasks = runs["delayed"][0]["num_tasks"]
    for pkg in runs:  # all runs must list the same problems in the same order
        for r in runs[pkg]:
            assert np.array_equal(r["test_problem_id"], runs["delayed"][0]["test_problem_id"])

    results = []
    for label, (pa, sa), (pb, sb), metric, subset in COMPARISONS:
        lo_t, hi_t = SUBSETS[subset]
        mask = (num_tasks >= lo_t) & (num_tasks <= hi_t)
        XA = metric_matrix(runs[pa], sa, metric)[:, mask]
        XB = metric_matrix(runs[pb], sb, metric)[:, mask]
        lo, hi, pb_ = boot(XA, XB)
        results.append((label, metric, subset, XA.mean() - XB.mean(), lo, hi, pb_,
                        p_seed(XA, XB), p_prob(XA, XB)))

    adj = holm(np.array([r[6] for r in results]))
    print(f"{'comparison':24s}{'metric':12s}{'set':>5s}{'diff':>9s}{'95% CI':>20s}"
          f"{'p_boot':>9s}{'p_seed':>9s}{'p_prob':>9s}{'p_holm':>9s}")
    for (label, metric, subset, d, lo, hi, pb_, ps, pp), ph in zip(results, adj):
        scale, unit = (100, "pp") if metric == "violation" else (1, "")
        ci = f"[{scale*lo:+.3f}, {scale*hi:+.3f}]"
        ps_txt = "   -" if np.isnan(ps) else f"{ps:.3f}"
        print(f"{label:24s}{metric:12s}{subset:>5s}{scale*d:+9.3f}{ci:>20s}"
              f"{pb_:9.3f}{ps_txt:>9s}{pp:9.3f}{ph:9.3f}")
    print("\nviolation differences in percentage points; accuracy differences in accuracy units.")
    print("Significant at 5% after Holm correction: p_holm < 0.05 (and 95% CI not containing 0).")


if __name__ == "__main__":
    main()
