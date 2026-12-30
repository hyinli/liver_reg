# Analysis code: liver regeneration axis versus hepatocellular carcinoma state

This repository contains the original analysis and figure-generation code for the
study "Hepatocellular carcinoma shares the regenerative proliferation program
without arresting at a specific regeneration stage".

## Contents

- `scripts/stage*.py`: stepwise analyses (literature and dataset verification,
  regeneration reference axis, bulk and single-cell projection, proliferation and
  cell-cycle controls, formal Cox modeling, 1:1 complete-cycle matching,
  independent cohort validation, fetal-program tests, termination-program
  confounder decomposition, normalization robustness, and true-positive
  sensitivity calibration).
- `scripts/manuscript_make_figures.py`: generation of main and supplemental figures
  from processed result tables.

## Data sources

All input datasets are publicly available and referenced by accession in the
manuscript: GSE6998, GSE243302, GSE244211, GSE326201, GSE125449, GSE189903,
GSE156625, TCGA-LIHC, and TCGA-CHOL. Gene sets are from MSigDB and orthologs from
MGI. No raw sequencing or clinical data are distributed in this repository.

## Reproducibility

Scripts use Python 3.12 with the packages listed in `requirements.txt`. Paths are
resolved relative to the parent directory of `scripts/`; place downloaded raw
inputs under `data/` and generated outputs under `results/` and `figures/`.
Random seeds are fixed inside the scripts (20261216 for clustering, 20261229 for
matching, permutation, and calibration).

## Privacy

This repository contains no personal contact details, accounts, credentials,
phone numbers, or local user identifiers.
