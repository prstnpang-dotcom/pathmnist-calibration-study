# Results and calculation map

Paths below are relative to this directory. Rows should be matched by labels, not by their physical line number.

| Manuscript result | Retained input | Reference result | Replay |
|---|---|---|---|
| Original Table 3 reproduction, 50/55 cells within tolerance | Published-cell transcription in `results/reproduction/paper_table3.csv` | `results/reproduction/table3_comparison.csv` | Inspect comparison; original upstream runs are not replayed here |
| A: source vs external, 89.80% vs 68.23% | `data/main/predictions_a.csv.gz` | `results/main/table2_source_external.csv` | `replay.py`, `source_transfer()` |
| B/C: six methods, four label budgets, 30 draws | `data/main/c_masks.csv.gz`, `c_test.csv` | `results/main/c_budget_summary.csv` | `replay.py`, `target_masks()` |
| C vs B primary and secondary intervals/criteria | Same masks and the preserved label ledger | `results/main/c_effects.csv`, `c_predeclared_criteria.csv`, `c_bootstrap_draws.csv` | `replay_intervals.R`, original 10,000 resamples for each comparison |
| B empirical criteria | `data/main/predictions_b.csv.gz` | `results/main/b_predeclared_criteria.csv`, `b_paired_difference.csv` | Saved evidence; B interval generation is not repeated by the portable entry points |
| Source-shift simulation contrasts | `data/simulation/s_predictions.csv.gz` | `results/main/s_mechanism_contrasts.csv` | `replay_intervals.R` |
| Review comparison at matched volumes | Masks plus `data/followup/patches.csv` | `results/followup/review_per_draw.csv`, `review_summary.csv` | `replay.py`, `review_metrics()` |
| 500-draw weakest-group risk and group means | `data/followup/refit_thresholds.csv`, `patches.csv` | `results/followup/risk_summary.csv`, `risk_per_draw.csv` | `replay.py`, `batch_risk()` |
| Refit the 500 calibration allocations | `data/followup/label_ledger.csv`, `patches.csv`, `data/main/c_config.json` | `data/followup/refit_thresholds.csv` | `replay.py --refit`, unchanged `source/extension/v3_methods.py` |

## Method names

| Paper label | Stored method ID | Fitting function key |
|---|---|---|
| Local CP | `local_split_cp` | `local` |
| B: common correction | `source_plus_correction` | `uniform` |
| C: group-adjusted correction | `penalized` | `penalized` |
| Half-budget common control | `matched_correction` | `matched_uniform` |
| Unpenalized group control | `unpenalized` | `unpenalized` |
| Target-only group control | `target_only` | `target_penalized` |

The 9.62% accepted-case error is the mean of 30 draw-specific error fractions, not the ratio of aggregate errors to aggregate accepted patches. The 251/500 event uses a worst-group shortfall strictly above 0.02, with the numerical boundary tolerance recorded in the code. The 30-draw and 500-draw group means must not be interchanged.
