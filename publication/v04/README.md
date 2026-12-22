# Delay and attenuation in decidualization · V04

[Project overview](../../README.md) · [Workflow](journal/figures/pipeline.pdf) · [Joint results](results/v04/joint_summary.csv) · [Expression profiles for two markers](journal/figures/markers.pdf)

## How to read this analysis

One record is one row of the GSE246591 count matrix in one culture. We transform counts to log2(1 + counts per million) and require an observed range of at least 0.5. Amplitude refers to this transformed scale. We compare a hypothetical delayed curve with the observed profile after fitting a new intercept and slope for each candidate curve.

- **D** is the root mean square fitting error divided by the observed range.
- **R** is the shifted range divided by the observed range. A nearly flat shift can have small D even if the shapes differ.
- **S** is the residual norm divided by the centered norm of the shifted profile. With a signed slope, S² = 1 − r², where r is the Pearson correlation. A sign reversal can therefore give S = 0. S is undefined for a constant shifted profile.

Our exploratory criteria are D < 0.05 and S < 0.20. The latter requires |r| above about 0.98. For a 24-hour shift, the fit uses six assumed baseline values, three measured values and one unknown level at 72 hours. We allow the unknown level to vary between the observations at 48 and 96 hours. This restriction excludes transient overshoots. The [withheld-measurement check](results/v03/masked_knots.csv) shows why the restriction matters.

Of 56,988 profiles, 2,315 allow D < 0.05 and one of those is always flat after shifting. A lower bound on S rules out close agreement for 2,177 of the 2,314 remaining profiles. Using just the seven early positions rules it out for 2,030. Using only the three measured matches rules it out for 583. We hold the selected records and the full variance denominator fixed for these comparisons.

For 137 records left unresolved by the nine fixed values, we test whether the **same** 72-hour value can satisfy both inequalities within a record. This value can differ across records. The test checks roots, endpoints and the intervening intervals. Direct regression at 4,097 equally spaced choices agreed for all 137. Of these, 91 meet both criteria and permit a slope strictly between 0 and 1. Requiring at least 1 count per million at three or more times leaves 30 of the 91.

## Verify the archived summaries

Run commands in this guide from `publication/v04`. Use a clean copy because recalculation updates derived files. Check the original file hashes before running analyses. PDF creation dates and numerical formatting can change on regeneration.

```bash
python3 verify.py
```

This offline check uses only the standard library. It verifies the public files against [SHA256SUMS](SHA256SUMS) and recomputes headline counts from [possible.csv](results/v04/possible.csv). The input matrix checksums are separate in [data/SHA256SUMS](data/SHA256SUMS).

## Reproduce the 24-hour comparison

Use Python 3.12 with [the analysis environment](requirements.txt). Keep Python assertions enabled. The download step uses NCBI GEO over HTTPS and verifies each file. To work offline, place the four original compressed files listed in the input manifest under `data/` first. If GEO replaces a file, check the accession and version before using it. The scripts expect the exact archived bytes.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/fetch_geo.py
python scripts/p7_v03_bounds.py
python scripts/p7_v04_joint.py
python scripts/p7_v04_figures.py
python scripts/build_graphical_abstract.py
```

The bounds script rebuilds the full per-record table from GSE246591. The joint script uses it for numerical cross-checks and reads the included donor permutations to check both tail conventions. The figure scripts use the archived power and paired comparison tables. The complete per-record outputs are generated locally in `results/v03/record_bounds.csv.gz` and `results/v04/all_24h.csv.gz`.

## Supporting analyses

| Study | Role | Output |
| --- | --- | --- |
| [GSE246591](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE246591) | Four primary cultures, ten times | [Bounds](results/v03/bounds_pooled.csv), [cutoffs](results/v04/sensitivity.csv), [markers](results/v04/examples.csv) |
| [GSE200200](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE200200) | Cell line, eight times with two libraries each | [256 assignments](results/v03_checks/GSE200200_all_splits.csv), [bounds](results/v03_THESC/bounds_pooled.csv) |
| [GSE243039](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243039) | Eight donors, five times | [70 label assignments per comparison](results/v03_checks/GSE243039_permutations.csv), [conditional power](results/v03_checks/GSE243039_first_gap_summary.csv) |

After the main calculation, run the following for additional checks. File names retain the versions in which each analysis was introduced.

```bash
python scripts/p7_grid_v02.py
python scripts/p7_pair_validation_v02.py
python scripts/p7_v03_second_series.py
python scripts/p7_v03_crosscheck.py
python scripts/p7_v03_schedule.py
python scripts/p7_v03_controls.py
python scripts/p7_v03_resolution.py
```

The following optional scripts regenerate the original simulation bank and paired comparisons. The simulation script writes under `results/`. The paired script stores a new run under `analysis_output/`. Compare its pairs table with the archived one in `results/real/` before using it to regenerate the paired figure. The CSV files in `evidence/` are historical numerical checks and a sample map.

```bash
python scripts/p7_cbac_KLAG_NOISE_V01.py
python scripts/p7_cbac_REAL_ROBUSTNESS_V02.py
```

## Output fields and limitations

In [possible.csv](results/v04/possible.csv), source_row starts at 1 after the header. minD, midD and maxD refer to the minimum, linear interpolation and maximum. L, early and only_measured are the three lower bounds on S. joint denotes simultaneous feasibility. atten also requires a fitted slope strictly between 0 and 1. CPM identifies profiles passing the additional expression screen. The [numerical checks](results/v04/checks.json) record the environment and solver agreement.

The marker examples and thresholds are retrospective. The 48-hour donor comparison gave an upper-tail count of 7/70, a doubled smaller tail of 0.20 and an absolute-contrast count of 16/70. The data do not establish a disease-specific delay. Simulated Gaussian noise levels are assumptions. No dataset supplies known biological onset times.

## Implementation notes

For the three-hour shift in GSE200200, no shifted time coincides with a measured time. In the sensitivity analysis that frees all unobserved values, including the history before stimulation, the minimum sum over these zero matches is zero. The release handles this case explicitly to avoid computing a mean of an empty array. The tabulated counts are unchanged. All 26 CSV summaries in the V03 and V04 results subdirectories were checked against a local replay with the four original compressed GEO inputs.
