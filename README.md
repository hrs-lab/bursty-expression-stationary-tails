# Stationary tails of bursty gene expression: reproducibility package

**Author:** Rongsheng Huang  
**Affiliation:** School of Science, Jimei University, Xiamen 361021, China  
**Email:** hrs@jmu.edu.cn

This repository provides the numerical verification code, aggregate data tables, and analysis outputs for a study of stationary-tail asymptotics in finite-state Markov-modulated bursty arrival processes with burst-induced promoter transitions and state-dependent degradation. It also contains the exploratory single-molecule analysis used to compare the model predictions with public yeast and mouse transcription data.

## Repository layout

- `code/verification/`: capped recursion, direct finite-generator checks, high-precision diagonal examples, and scaling-limit comparisons.
- `code/experiment/`: reconstruction from public source archives, aggregate tables, field bootstrap intervals, marker-threshold scans, moment-bound diagnostics, held-out count checks, and figure generation.
- `code/experiment/*.csv` and `code/verification/*.csv`: aggregate inputs and selected outputs. Individual-cell tables and external raw archives are not included; the full raw-data reconstruction is performed by `code/experiment/run.sh`.

## Quick offline check

Requires Python 3.12 with NumPy and SciPy. From the repository root:

```bash
python -m pip install -r code/experiment/requirements.txt -r code/verification/requirements.txt
python code/experiment/check_summary.py
python code/experiment/check_identity.py
bash code/verification/run_checks.sh
```

`check_summary.py` recomputes the primary yeast effects, field-bootstrap intervals, matched-rate bounds and gaps, covariance gaps, and mouse contingency-table results from the bundled aggregate tables. `check_identity.py` checks the stationary moment and noisy-marker identities on a capped chain. `run_checks.sh` runs the independent numerical verification suite and writes its reports under `code/verification/`.

## Full reconstruction

From the repository root:

```bash
bash code/experiment/run.sh
```

The full analysis downloads the public source archives, verifies their SHA-256 digests, reconstructs the cell and nuclear pairings, and regenerates the aggregate tables and empirical figure. It requires network access and roughly 24 MB of ranged transfers for the yeast archive plus the mouse workbook archive.

## Public data sources

1. Fu et al. (2022), *eLife* 11:e82493, https://doi.org/10.7554/eLife.82493. Yeast PP7-GAL10 data: https://osf.io/d5nvj/ and https://osf.io/wamg7/ (`smFISH_PP7-GAL10.zip`, SHA-256 `9a7bccf6aefc894b0558d88742160f231d2dba73e35b7fcc8f1fc75ce8573dbd`). The code reads the release tables and masks; it does not rerun image segmentation. The original authors' pipeline is at https://github.com/Lenstralab/smFISH.
2. Gómez-Schiavon et al. (2017), *Genome Biology* 18:164, https://doi.org/10.1186/s13059-017-1297-9. Mouse cortical neuron Npas4 data: BayFish v1.0.0, https://doi.org/10.5281/zenodo.830056. The code uses `DATA/DataMerged_Npas4.xlsx` (SHA-256 `d5d950480f5e639286351af15fa293b1701439216f9f871239f316d4d2a3ef9b`).

## Data dictionary

- `gal10_primary.csv`: high- and low-group cell counts and marker-positive counts for each yeast data set, the difference between high-group and full-sample positive fractions, and field-bootstrap percentile intervals.
- `mouse_primary.csv`: corresponding counts, differences, cell-bootstrap intervals, and two-sided Fisher exact p-values for the mouse Npas4 snapshots.
- `field_totals.csv`: one row per imaging field; sums of $Y$, $Y^2$, marker-positive cells, $Y\ge5$ cells, and boundary cells with $Y=5$ and marker zero.
- `bounds.csv`: primary-selection rows for the observable moment bound at $m=5$ and $m=10$; `bounds.py` regenerates the complete grid.
- `thresholds.csv`: marker-enrichment sensitivity scans over cytoplasmic thresholds and nuclear-intensity cutoffs for the yeast data.
- `predict.csv`: leave-one-data-set-out marginal count checks at thresholds 5, 8, and 10.
- `qc_sensitivity.csv`: primary effect under alternative cell-selection rules.
- `gal10_primary.csv`: high- and low-group cell counts and marker-positive counts for each yeast data set, the difference between high-group and full-sample positive fractions, and field-bootstrap percentile intervals.
- `standardized.csv`: within-field and within-field-plus-area standardized differences.
- `flux.csv`: supplementary marker-readiness flux diagnostic.
- `audit.csv`: normalization constants and checks against released marginal counts and reported peak values.
- `code/verification/*.csv`, `*.txt`, `*.log`: numerical verification outputs described by the scripts in the same directory.

## Empirical notes

The reported single-cell effects are exploratory and conditional on the released technical data sets, masks, and calibration. The marker is a proxy for recent transcription, not a direct observation of promoter readiness. No gene-specific transition rates are inferred. The yeast primary bootstrap resamples whole fields within each data set (20, 30, 35, and 50 fields; 10,000 replicates; NumPy `default_rng` seed 732061). Intervals are pointwise percentile intervals. All calculations use the aggregate tables included here or the public source archives named above.

## Acknowledgment

The author acknowledges support from the National Natural Science Foundation of China (Grant No. 12401641).