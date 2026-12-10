# Dataset sources

- [source_manifest.csv](source_manifest.csv) records the exact nine benchmark inputs for
  the canonical cohort audit, including the upstream URLs, sizes, and SHA-256 digests.
  The Dataverse URLs select the original export for Caco2 and P-gp and the
  tabular export for HIA. These export formats can have different bytes for
  the same data.
- [openadmet_cyp.zip](openadmet_cyp.zip) contains the three unchanged OpenADMET CYP Challenge
  snapshots used for TDI and direct inhibition in this study. Credit OpenADMET,
  [CYP Challenge Train/Test Dataset](https://doi.org/10.57967/hf/11464).
  The folder includes the original dataset card, Apache-2.0 license, URLs and hashes.
- [screening_conditions.csv.gz](screening_conditions.csv.gz) contains
  18,720 condition-level records. Each record aggregates 28 paths in one
  endpoint/representation/bank/prefix/budget/strategy condition. The hit-count
  standard deviation uses the 28 paths as the population. The data support
  recomputation of screening means, path hit variability, and differences from S0.
- [Dataset version mapping](../results/final_dataset_version_mapping.csv) records
  the cohort, label and checksum scopes used in the paper.
