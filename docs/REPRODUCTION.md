# Reproducing the October 2026 experiments

The versioned artifact accompanies the October 1, 2026 manuscript. Its Git tag is `reproducibility-2026-10-06`, commit `098339aeec36634f35582853a0db28ef0e1891b3`. The table numbers below follow that version. Its final joint-screening configuration uses two dual references. [Frozen release](https://github.com/sillypeach/dips-pr/releases/tag/reproducibility-2026-10-06) · [File manifest for this checkout](../release_manifest.json)

## Outputs and inputs

| Output | Observations and comparison | Input in this checkout |
| --- | --- | --- |
| Synthetic prediction, Table 1 | C2, C4, C8 and L2–5, each with five datasets and nine estimators | Per-seed scores in [the synthetic snapshot](../paper_snapshot/paper_table_values_synthetic.json) |
| Synthetic support recovery, Table 2 | The same 20 datasets, scored against their generating itemsets | Precision, recall, F1 and model size in [the synthetic snapshot](../paper_snapshot/paper_table_values_synthetic.json) |
| Pruning, Table 3 | Seven designs, five complete 101-penalty paths per design | [3,535 path-point records](../experiments/pruning/evidence/points.csv) and [configurations](../experiments/pruning/config.json) |
| Component comparisons, Table 4 | Three designs, five seeds, five configurations. Three configurations appear in the main table | [7,575 path-point records](../experiments/ablation/evidence/points.csv) and [configurations](../experiments/ablation/config.json) |
| Observational prediction summaries | Twenty-five endpoints, eight methods and five overlapping grouped splits. Sample SD describes variation across splits | [Archived aggregate score references](../paper_snapshot/paper_table_values_hiv.json) |

## Rebuild tables from recorded results

Run from the repository root. The following commands use only the Python standard library. Choose new output directories for pruning and component reconstruction.

```sh
python3 reproduce.py tables --output results/tables
python3 reproduce.py pruning paper --output results/pruning-table
python3 reproduce.py ablation paper --output results/component-table
```

The first command recomputes 561 summary cells and writes a CSV and a LaTeX table for each results group, plus `verification.json`. Every prediction mean and sample SD uses five recorded values. For example, the C4 `DIPS-PATH` row for test R² in `synthetic_prediction.csv` gives mean 0.9802573 and sample SD 0.0023678. The archive checks both quantities against the reference with relative and absolute tolerance of 2 × 10⁻¹².

The other commands reconstruct the traversal summaries from individual penalties. The pruning output contains seven rows in `table3.csv` and 35 paths in `seed_paths.json`. The component output contains nine displayed rows in `table4.csv` and all five configurations in `all_arms.json`. The subtree-only and individual-pattern-only arms each use one reference. Comparing the archived joint arms with one and two references holds both screening tests on.

## Connect a synthetic input to its output

The [C2 example input](../experiments/synthetic/inputs/data/count_02_s2609271101.json) contains 2,000 transactions over 64 items, their count responses, two generating itemsets, and row indices for 1,400 training and 600 test observations. Its [saved folds](../experiments/synthetic/inputs/folds/count_02_s2609271101.json) specify the three training folds used for predictive model selection. The pruning table uses the entire outer training path.

With the numerical dependencies installed, count this dataset's eligible patterns directly from the training records.

```sh
python reproduce.py pruning count --dataset count_02_s2609271101 --output runs/c2-count
```

The command prints `Dictionary: 50336 complete` and writes `dictionary.json`. Patterns are closed on the training rows, occur at least 21 times, and contain at most four items. For this seed the archived pruning output records 400 traversals and 773,582 eligible pattern visits after screening. The path exclusion rate is 1 − 773,582 / (50,336 × 400) = 0.961579. Each repeated opportunity contributes to the denominator. This statistic measures screening at the candidate stage. Time and actual visited nodes are reported separately.

## Run the numerical experiments

Use the environment setup in the [README](../README.md). Historical fits ran on Linux with Python 3.10.12. The supplied entry point selects one BLAS thread per process. The optional LCM+Lasso control additionally needs the official LCM 5.3 source and a C compiler. Its experiment guide lists the upstream terms and checksum. [LCM setup](../experiments/synthetic/README.md#optional-external-lcm-dependency)

- **Prediction and recovery.** Each simulated dataset has three fold-specific paths and a complete outer-training path of 101 penalties. Training-fold RMSE selects the predictive model. The reported DIPS recovery diagnostic instead selects the point with best F1 using the known simulated truth. The two baseline recovery rows use predictive selection. [Inputs, commands and aggregation](../experiments/synthetic/README.md)
- **Pruning.** The README command fits an outer-training path for one original C2 dataset. Fresh fits emit per-penalty gap and optimality checks. A full seven-design run covers 35 datasets. [Path fitting and counting](../experiments/pruning/README.md)
- **Components.** All five configurations share data and solver settings. The complete comparison spans 75 paths. The small generated fixture exercises the numerical code separately from the study tables. [Component experiments](../experiments/ablation/README.md)

For an installation check, use the same virtual environment and run the following commands.

```sh
python -m pip install -r requirements-dev.txt
python reproduce.py verify
python reproduce.py test -q
python reproduce.py synthetic verify-generator
```

The generator check reconstructs 40 count/length datasets and checks the five shared-pattern inputs by hash. Table reconstruction checks arithmetic on archived runs. Fresh fitting recomputes coefficients and can produce platform-dependent floating-point and timing differences. [Recorded validation](VALIDATION.md) · [Software citation](../CITATION.cff)

The October release directs users to cite the manuscript and versioned software. Contact the authors for reuse permissions for the project code. External LCM is distributed by its authors under the terms linked above.
