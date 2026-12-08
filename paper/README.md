# PathMNIST study manuscript

Revised research manuscript, 8 December 2026. The study concerns source-to-target calibration on colorectal histology patches, limited target-label budgets and offline review policies.

## Build

From this directory, run twice:

```text
xelatex -interaction=nonstopmode -halt-on-error -jobname=PathMNIST_Calibration_Shift main.tex
```

The tested local build uses XeLaTeX (TeX Live 2025), Cambria, Calibri and Consolas. The PDF and figure files are supplied so that reading does not require a TeX installation. A clean operating-system installation has not been tested.

## Figures

`render_figures.py` redraws all six figures from the retained, unmodified CSV summaries in `figure_data/`. It needs Python, NumPy, pandas and Matplotlib. Run:

```text
python render_figures.py
```

Redrawing figures is presentation work, not a new statistical analysis or a repeat of model training. `figure_data/SHA256.json` identifies the exact inputs. Figure 4 retains all eight scenarios and their uncertainty bars while changing the panel arrangement to four rows by two columns.

The sibling `code/README.md` describes the available computational replay. `code/RESULTS_INDEX.md` locates the study outputs and their provenance. The historical research archive remains separate from this presentation package.
