"""
Default (18 November runs) against tuned (final runs), both with checkpoint
selection on the validation set and the same budget of 32,000 episodes.

Default: OUTPUT/MultiCluster/<env>/<mode>_n4_seed28-30/*/checkpoint_eval.json
  (MultiCluster/evaluate_checkpoints.py run on the code of 18 November, the
  code the runs were trained with; their checkpoints stop at 32,000 episodes).
Tuned: OUTPUT/MultiCluster/<env>/<mode>-tuned_*_seed28-37/*/
  checkpoint_eval_32k.json (best validation checkpoint within 32,000
  episodes, tested once).
Both: test min-accuracy of the selected checkpoint, mean and sd over seeds.

Usage (from the repository root):
    .venv/bin/python analysis/default_vs_tuned_ckpt.py
Output: printed table, OUTPUT/MultiCluster/plots/groups/
        default_vs_tuned_ckpt.json
"""
import glob
import json
import os

import numpy as np

RUNS = "OUTPUT/MultiCluster"
OUT = os.path.join(RUNS, "plots", "groups")
ENVS = ("Combined_Reward", "Delayed_Reward")
# mode label: (default run prefix, tuned run prefix; the tuned averaging
# period differs per environment, hence the wildcard)
MODES = {
    "none": ("none_n4", "none-tuned_n4"),
    "params": ("params_n4", "params-tuned_n4"),
    "buffer": ("buffer_n4", "buffer-tuned_n4"),
    "average-full": ("average-full10_n4", "average-full*-tuned_n4"),
    "average-ring": ("average-ring10_n4", "average-ring*-tuned_n8"),
    "vdn": ("vdn_n4", "vdn-tuned_n4"),
    "qmix": ("qmix_n4", "qmix-tuned_n4"),
    "ppo-shared": ("ppo-shared_n4", "ppo-shared-tuned_n4"),
    "ppo-separate": ("ppo-separate_n4", "ppo-separate-tuned_n4"),
}


def load(env, prefix, seeds, name):
    out = []
    for s in seeds:
        f = glob.glob(os.path.join(RUNS, env, f"{prefix}_seed{s}", "*", name))
        if len(f) != 1:
            raise FileNotFoundError(f"{env}/{prefix}_seed{s}: {f}")
        out.append(json.load(open(f[0])))
    return out


def stats(results):
    acc = np.array([r["test_selected"]["min_accuracy_mean"] for r in results])
    viol = np.array([r["test_selected"]["violation_rate"] for r in results])
    return {"acc": float(acc.mean()), "acc_sd": float(acc.std(ddof=1)),
            "viol": float(viol.mean()), "n": len(acc),
            "acc_seeds": acc.tolist(),
            "selected_episodes": [r["selected"]["episodes"] for r in results]}


rows = []
for env in ENVS:
    for mode, (dflt, tuned) in MODES.items():
        d = stats(load(env, dflt, range(28, 31), "checkpoint_eval.json"))
        t = stats(load(env, tuned, range(28, 38), "checkpoint_eval_32k.json"))
        rows.append({"env": env, "mode": mode, "default": d, "tuned": t,
                     "gain": t["acc"] - d["acc"]})

print(f"{'env':9}{'mode':14}{'default':>15}{'tuned':>15}{'gain':>8}"
      "   default sel. (k ep.)  tuned sel. (k ep.)")
for r in rows:
    d, t = r["default"], r["tuned"]
    print(f"{r['env'][:8]:9}{r['mode']:14}"
          f"{d['acc']:7.3f} ± {d['acc_sd']:.3f}{t['acc']:7.3f} ± {t['acc_sd']:.3f}"
          f"{r['gain']:+8.3f}   {[e // 1000 for e in d['selected_episodes']]}"
          f"  {sorted(e // 1000 for e in t['selected_episodes'])}")
gains = np.array([r["gain"] for r in rows])
print(f"mean gain {gains.mean():+.3f}, total {gains.sum():+.2f}")
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "default_vs_tuned_ckpt.json"), "w") as f:
    json.dump(rows, f, indent=2)
