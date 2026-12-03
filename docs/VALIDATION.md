# Numerical verification

Run the following checks after installing the dependencies in the [reproduction guide](REPRODUCTION.md). The first two commands use the shipped synthetic inputs and saved statistics. The last two fit small synthetic problems and compare the results with an independent full-dictionary audit.

```bash
python reproduce.py verify
python reproduce.py synthetic verify-generator
python reproduce.py pruning smoke --output results/pruning-smoke
python reproduce.py ablation smoke --output results/ablation-smoke
```

| Check | Expected result |
| --- | --- |
| Release integrity | Every file listed in the release manifest matches its SHA-256 digest. |
| Saved statistics | The table builder reconstructs 561 summary cells using the archived seed values and sample standard deviations. |
| Synthetic inputs | All 45 dataset and fold pairs match their reference hashes. For the 40 count and length datasets, the generator also reproduces the observations, generating terms and fold assignments. The generating means allow floating-point roundoff. |
| Screening | The smoke runs check the fitted objective gap and optimality conditions over the full synthetic dictionary at every fitted penalty. |

In a Git checkout, `python reproduce.py verify --check-tracked` additionally checks that the manifest covers every tracked file except the manifest itself. Source archives use the ordinary `verify` command.

For the archived experiment tables, the pruning summary covers seven conditions and the displayed ablation covers nine condition/arm combinations. The [reproduction guide](REPRODUCTION.md) gives the commands and explains how to interpret the exclusion counts.

The [October 2026 validation record](../VALIDATION.json) reports the original environment, test scope and one fitted synthetic Ridge benchmark. The [synthetic validation record](../experiments/synthetic/VALIDATION.json) gives its selected penalty and numerical agreement. Timing depends on hardware and numerical libraries.
