# PathMNIST calibration under cohort shift

Research companion materials for Bo Pang's study of source-to-target conformal calibration, limited target labels, and prediction-set-based review on PathMNIST.

The question is whether source-derived thresholds help a fixed classifier on a new cohort when target labels are scarce. The study separates the published pooled-cohort reproduction from the cohort-separated extension. It compares local calibration, common source correction, and group-adjusted correction at matched total label budgets, then examines variation across labeling draws and offline review policies.

## Main findings

- With the source model and thresholds fixed, overall coverage fell from 89.80% on the source holdout to 68.23% on the external cohort.
- At 128 labels, group-adjusted correction reduced mean set size from 4.688 to 3.072 relative to common correction, but did not meet the prespecified weakest-group improvement criterion. Local CP had mean set size 1.507; it is not the baseline for that reduction.
- In 251 of 500 repeated label allocations, group-adjusted correction left at least one prediction-defined group below 88% coverage, despite each group's mean coverage exceeding 90%.
- At matched review volumes, the set-based rule did not outperform confidence ranking in mean error capture. These are offline patch-level comparisons, not clinical outcomes.

The contribution is an empirical extension and assessment of existing ideas, not a new general conformal-coverage theorem. Groups are overlapping sets of predicted tissue classes, not patient or demographic groups. See [RESULTS_INDEX.md](RESULTS_INDEX.md) for evidence locations and [DATA_AND_SOURCES.md](DATA_AND_SOURCES.md) for attribution.

## Quick start

Use Python 3.11 or later. The tested environment used Python 3.12, NumPy 1.26.4 and SciPy 1.15.3. From this directory:

```text
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on macOS/Linux), then:

```text
python -m pip install -r requirements.txt
python replay.py --refit --out replayed
```

Choose a new output directory for another run. The command checks retained-file hashes, recalculates source-transfer and target-budget point estimates from prediction masks, reconstructs review metrics, recomputes the 500-draw event frequencies and exact binomial intervals, and refits the saved 500 label allocations. The `--refit` option also runs the calibration solver's existing numerical fixtures. It produces `replay.json`; a successful run prints `PASS: 1879 comparisons`.

The main entry point is [replay.py](replay.py), written for this companion package. It reads real retained records; it does not train the classifier or create substitute observations. The shorter `python replay.py --out replayed-basic` omits refitting.

## Paired bootstrap and simulation summaries

With R 4.4.1 (base R is sufficient for these entry points), run from this directory:

```text
Rscript --vanilla replay_intervals.R replayed-r
```

This calls the retained `v3_c_tables` and `v3_simulation` functions with their original seeds. It regenerates two 10,000-resample patch-bootstrap comparisons, compares every saved bootstrap draw, the effect intervals and decision criteria, and regenerates simulation summaries from saved simulation predictions. The simulation inputs are synthetic research data and are separate from the pathology observations. This command does not regenerate all simulation predictions or perform a patient-level bootstrap.

The six table comparisons are checked to numerical tolerance `1e-10`. See [VERIFICATION.md](VERIFICATION.md) for what was actually run and what remains outside the checks.

## Contents

| Directory/file | Purpose |
|---|---|
| `replay.py` | Portable recalculation and optional calibration refit |
| `replay_intervals.R` | Portable invocation of the retained bootstrap and simulation analysis |
| `data/main/` | Frozen scores, masks, test IDs, calibration ledger, thresholds and fitting trace |
| `data/followup/` | Patch scores, 500 label orders and fitted thresholds |
| `data/simulation/` | Retained synthetic predictions |
| `results/` | Reference outputs, not new measurements |
| `source/extension/` | Original design, fitting, simulation and R analysis implementations |
| `source/reproduction/` | Original reproduction wrappers; upstream implementation is obtained separately |
| `source/followup-review/` | Original follow-up orchestration and analysis |
| `source/audit/` | Original validation implementations |
| `SOURCE_MANIFEST.json` | Original relative paths and SHA-256 hashes of retained files |

The `source/` files are unchanged research implementations retained for inspection. Several original orchestration scripts expect the historical directory tree, approval receipts, raw data or a native IDE. They are **not** advertised as independent commands in this reorganized package. Use the two documented entry points above. The historical implementation is kept unchanged so that its origin and calculation choices remain inspectable; new portability work is confined to the new entry points.

## Scope and limitations

The classifier and cohort are fixed. Repeated calibration batches are not new external cohorts. Available records do not provide a verified patch-to-patient/slide mapping; patch-level bootstrap intervals therefore cannot establish patient-level uncertainty or hospital-level fairness. Average coverage and the risk of a poorly covered realized batch answer different questions. An offline review allocation is not evidence that clinicians improve outcomes.

Raw images, upstream source, model weights, personal correspondence, local environment files and historical IDE logs are not bundled. This package supports analysis-level replay and inspection of retained research code, not a fresh end-to-end reproduction from image download to trained model. No public repository URL is claimed until publication.
