# multiple_runs_statistics

Multi-seed training / evaluation / stats for **A1 VDN** and **MAJ VDN** only
(DQL baseline stays in `Single_run_stat_tests` for now).

Nothing under `RL_AGENTIC_JAN_A1_multiseed` or `RL_AGENTIC_JAN_MAJ_multiseed` is modified.
Launchers import those projects and redirect checkpoints + eval JSON here.

```
multiple_runs_statistics/
  config/seeds.txt          # seeds to train (42–45; no seed 28)
  config/paths.yaml         # pointers to A1_multiseed / MAJ_multiseed
  runs/<METHOD>/seed_<N>/   # training outputs
  data/raw/<METHOD>/seed_<N>/  # eval JSON (team VDN)
  data/seed_metrics.csv     # aggregated means for stats
  results/  figures/        # ANOVA / plots
  scripts/
```

## Setup (stats venv)

```bash
cd /Users/janbartolini/Desktop/THESIS_RUN_FOLDERS/multiple_runs_statistics
./setup_venv.sh
source .venv/bin/activate
```

Training/eval need each project's own ML stack (torch, ray, RL4CC). Activate that
env when calling `train_seed.py` / `eval_seed.py` / `run_all_seeds.sh`.

## Train seeds (A1 + MAJ)

Edit `config/seeds.txt` if needed, then (from an env that can train):

```bash
# optional shorter runs while debugging:
# MAX_ITERS=2000 ./scripts/run_all_seeds.sh A1

./scripts/run_all_seeds.sh          # A1 and MAJ, all seeds
# or one method:
./scripts/run_all_seeds.sh MAJ
```

Per-seed:

```bash
python scripts/train_seed.py --method A1 --seed 42
python scripts/eval_seed.py  --method A1 --seed 42
```

Eval writes under `data/raw/...` via an in-memory `RESULTS_DIR` patch, so the
existing `*_VDN_eval_results` folders are never overwritten.

Optional helper (not used by default): `scripts/register_existing_big3.py` can
copy an existing eval into `data/raw/`, but multi-seed claims should use freshly
trained seeds from `seeds.txt`.

## Stats after several seeds

```bash
source .venv/bin/activate
python scripts/collect_seed_metrics.py
python scripts/run_seed_level_tests.py
```

Outputs: `results/` (ANOVA/Kruskal/ANCOVA tables, `REPORT.md`) and `figures/`.
