# Data and implementation sources

- **PathMNIST / MedMNIST v2:** Yang et al., Scientific Data 10, 41 (2023), https://doi.org/10.1038/s41597-022-01721-8 . Dataset release: https://zenodo.org/records/6496656 . The raw NPZ used by the historical experiment has SHA-256 `81823f52dc622e69db2db4c72f8e8e617938dd6864d3c1f23d4e49724a28ea72`. Raw images are not redistributed here. Retained scores, labels, IDs and derived predictions refer to that benchmark and are not newly collected clinical data.
- **Original colorectal histology data:** Kather et al., PLOS Medicine 16, e1002730 (2019), https://doi.org/10.1371/journal.pmed.1002730 ; archive https://zenodo.org/records/1214456 . No patient or slide key is supplied by this package.
- **GC-FCP method and upstream implementation:** Wen, Simeone and Xing, *Efficient Federated Conformal Prediction with Group-Conditional Guarantee*, https://proceedings.mlr.press/v337/wen26a.html ; https://github.com/HaifengWen/GC-FCP , historical commit `611a7f7eaf2924fd53183bc507fe32f8143fd928`. The upstream checkout is not bundled. The scripts under `source/reproduction/` are wrappers and checks, not a claim to authorship of the upstream method.

The present study's empirical work covers the reproduction assessment, cohort-separated extension, fixed-label-budget comparisons, simulation diagnostics and offline review analysis. The research methods and implementation precedents remain attributed to their original sources. `SOURCE_MANIFEST.json` records each retained file's original project-relative location and hash; it is not a claim that every underlying method originated in this study.

## Redistribution status

This is a prepared review copy, not a published open-source release. No blanket software or data license is assigned by this package. Original data and third-party implementations retain their own terms. Before public release, select a license only for material the repository owner is entitled to license, retain the above attribution, and confirm the applicable terms for the derived data. Public visibility alone does not grant a general reuse license. Do not upload the historical upstream checkout merely because it can be cloned.

## Dataset terms checked for this release candidate

The [official MedMNIST README](https://github.com/MedMNIST/MedMNIST#license-and-citation) identifies PathMNIST as CC BY 4.0 (the non-commercial exception is DermaMNIST). Retained labels and derived scores/masks in this package are transformations and analysis outputs from PathMNIST, not original images. Attribution and source links are provided above; see the [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/). No license is granted here on behalf of the upstream GC-FCP authors.
