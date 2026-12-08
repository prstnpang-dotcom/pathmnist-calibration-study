# Verification record — 8 December 2026

The retained data and historical implementations are identified by `SOURCE_MANIFEST.json`. New entry-point hashes at verification:

- `replay.py`: `1b7db218cecb4eb35de418104655f3b2fbed7bbea8f40975932357e45142eb77`
- `replay_intervals.R`: `b3b728ae305aee7d04266578cae63e989ecc9c4db52e9ae5e023d8386b5f5e83`
- `SOURCE_MANIFEST.json`: `07cf4d1a835d849d88814a776985692ea6678c1d1b2c307ba4f001cda667516d`

## Executed

Environment: Windows, Python 3.12.0, NumPy 1.26.4, SciPy 1.15.3, R 4.4.1. An existing research Python environment was used; installation into an entirely fresh environment and other operating systems were not tested.

| Command/check | Expected | Observed |
|---|---|---|
| `python -c "import replay; print(replay.verify_inputs())"` | All retained hashes match | 79 files passed |
| `python replay.py --refit --out ../verification/replay-final` | All recalculations and refits match | PASS, 1,879 comparisons |
| Independent invocation into `../verification/replay_independent` | Same substantive comparisons | PASS, 1,879 comparisons; preceding version differed only in report scope wording |
| `Rscript --vanilla replay_intervals.R ../verification/r-replay-root` | Original bootstrap draws and result tables match | Six MATCH tables and PASS |
| Reuse `../verification/replay-final` as output | Reject overwrite | FileExistsError, exit 1 as intended |
| Parse all packaged Python files | No syntax errors | 15 files passed |
| Bounded textual scan of packaged source and metadata | No exposed personal workspace paths or obvious credential declarations | No matches; not a comprehensive secret-scanner guarantee |

The R comparisons cover `c_effects.csv`, `c_budget_summary.csv`, `c_predeclared_criteria.csv`, `c_bootstrap_draws.csv`, `c_band_diagnostics.csv` and `s_mechanism_contrasts.csv`. Two comparisons each use the original 10,000 shared patch resamples. Numeric comparison tolerance is `1e-10`. Startup locale warnings in this Windows R environment did not prevent the run; it exited successfully.

The Python checks include all six methods at all four budgets, the source-transfer point estimates, two actual review policies, three 500-draw risk summaries and their exact binomial intervals, calibration fixtures, and all 500 saved calibration allocations for the three main methods. Refitting is checked at `1e-9`; other numeric comparisons use `1e-10` unless an exact count is required.

## Not newly executed

No classifier retraining, upstream published-table rerun, new clinical evaluation, regeneration of every simulation prediction, or A/B bootstrap regeneration was performed. Source masks and scores remain retained experimental inputs. The verification supports the documented analysis replay, not every possible historical script invocation or a fresh image-to-model reproduction. Historical observations must not be presented as new runs.

Full execution receipts accompany the separate review delivery. Local review transcripts are not included in this repository.
