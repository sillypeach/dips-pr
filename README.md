# DIPS-PR

DIPS-PR fits sparse Poisson regression models whose predictors are combinations of binary items. In a transaction dataset, a predictor is active when a record contains every item in the combination. The solver searches a tree of these patterns, fits a working set of coefficients, and uses dual bounds to prune branches. A separate check evaluates the fitted solution against the full eligible dictionary at each penalty.

For one simulated count dataset with 64 items, 50,336 patterns qualified on the training rows. Across 400 traversals of the regularization path, screening excluded 96.16% of eligible pattern opportunities before candidate selection. The example below reconstructs that result. In a separate four-interaction design, the cross-validated model attained a mean held-out R² of 0.980 across five simulated datasets (sample SD 0.002). [Study design and evidence](docs/REPRODUCTION.md)

## Reconstruct a regularization path summary

The October 2026 experiment includes four-item interactions, their training/test splits, and the traversal counters recorded during fitting. The following example rebuilds the summary of the original C2 path with Python 3.10 or later and its standard library. Run it from a checkout of this repository, using a fresh output directory.

```sh
python3 reproduce.py pruning paper --output results/pruning
python3 - <<'PY'
import json
from pathlib import Path

rows = json.loads(Path("results/pruning/seed_paths.json").read_text())
path = next(row for row in rows if row["dataset_id"] == "count_02_s2609271101")
print(path["eligible_patterns"], path["traversals"], path["remaining_eligible_pattern_visits"])
PY
```

The output is `50336 400 773582`. Each traversal starts with the same 50,336 eligible patterns. Of the 20,134,400 opportunities across the path, 773,582 survived screening. Repeated visits count each time a pattern is considered.

## Fit a model

Use Linux with Python 3.10 or macOS with Python 3.12 for the CPU solver. From the repository root, install the pinned numerical dependencies and fit the 101 penalties for the example dataset.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py pruning run --dataset count_02_s2609271101 --output runs/c2-path
```

The output directory contains the dictionary count, calibration and per-penalty results, including the independent checks. The recorded fit for this dataset took about 321 seconds on the study hardware, excluding dictionary counting, calibration, auditing and file output. The path uses the training rows in the bundled synthetic dataset. [Synthetic prediction and model selection](experiments/synthetic/README.md) · [Pruning](experiments/pruning/README.md) · [Component comparisons](experiments/ablation/README.md)

## Research artifact

The October 6 release accompanies *Dual-Guided Screening of High-Order Interaction Patterns for Poisson Regression* by Ran Tao, Minrui Chen and Hiroto Saigo. It includes the two-reference solver used for the reported comparisons, synthetic inputs and archived per-seed evidence. The reproduction guide maps each result to its inputs and command. [Reproduction guide](docs/REPRODUCTION.md) · [Frozen release](https://github.com/sillypeach/dips-pr/releases/tag/reproducibility-2026-10-06) · [Citation](CITATION.cff)
