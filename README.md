# PathMNIST calibration under cohort shift

Research companion materials for Bo Pang's study of conformal calibration under cohort shift, limited target labels, and offline review on colorectal histology patches.

**[Read the paper](paper/PathMNIST_Calibration_Shift.pdf)** · **[Run the analysis](code/README.md)** · **[Find the results](code/RESULTS_INDEX.md)** · **[Verification](code/VERIFICATION.md)**

## Research question

Can source-derived calibration information improve prediction sets on a new cohort when target labels are limited? This study separates the published pooled-cohort reproduction from a cohort-separated extension, compares methods at matched total label budgets, and examines variation across calibration batches and offline review policies.

## Findings

- Fixed source thresholds gave 89.80% coverage on the source holdout and 68.23% on the external cohort.
- At 128 target labels, group-adjusted correction reduced mean set size from 4.688 to 3.072 relative to common correction, but did not meet the prespecified weakest-group improvement criterion. Local CP's mean set size was 1.507.
- Across 500 calibration batches, group-adjusted correction left at least one prediction-defined group below 88% coverage in 251 batches, despite every group's mean coverage exceeding 90%.
- At matched review volumes, the set-based rule did not outperform confidence ranking in mean error capture.

These are conditional, patch-level research findings. The groups are based on predicted tissue classes, not patients, hospitals or demographic categories. Offline review metrics are not clinical outcomes.

## Reproduce the analysis

From the repository root, enter `code/` and follow its environment instructions:

```text
cd code
python -m pip install -r requirements.txt
python replay.py --refit --out replayed
Rscript --vanilla replay_intervals.R replayed-r
```

The Python entry point recalculates retained predictions and refits 500 saved calibration allocations. The R entry point regenerates paired bootstrap comparisons and simulation summaries. The tested environment used Python 3.12.0, NumPy 1.26.4, SciPy 1.15.3 and R 4.4.1. This is analysis-level replay; it does not retrain the image classifier.

## Repository contents

| Location | Contents |
|---|---|
| `paper/` | Research PDF, editable LaTeX, vector figures and figure-generation inputs |
| `code/replay.py` | Portable point-estimate, risk and calibration-refit checks |
| `code/replay_intervals.R` | Original paired bootstrap and simulation-summary replay |
| `code/data/` | Retained experimental predictions, scores, thresholds and label allocations |
| `code/results/` | Reference outputs linked to manuscript findings |
| `code/source/` | Historical research implementation for inspection |

Historical orchestration scripts retain their original dependencies and directory assumptions. Use the documented portable entry points; see [code documentation](code/README.md) for details.

## Sources and reuse

The study builds on GC-FCP and PathMNIST/MedMNIST. It does not claim authorship of the upstream methods or data. See [data and implementation sources](code/DATA_AND_SOURCES.md) for publication links, the pinned upstream commit, dataset attribution and redistribution status. Raw images and the upstream code checkout are not included. No blanket software license has been assigned to this release candidate.

The available patch records do not provide a verified patient/slide mapping. Repeated calibration batches do not constitute independent cohorts, and patch-bootstrap intervals do not establish patient-level or hospital-level guarantees.
