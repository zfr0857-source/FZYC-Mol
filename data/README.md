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

## Experiment results for the full paper

[paper_experiment_data.zip](paper_experiment_data.zip) contains the original
R12.9 score records for the nine primary endpoints (25,920 inner and 8,640
outer rows), the historical five-endpoint Registry A/B score panels, score
tables for the canonical refits, and archived temporal scores and split counts.
It also includes 104 worksheet exports indexed by the submission's supplementary
table numbers S1–S82. The early S1–S52 experiments and the later S53–S82 tables
are both included. The archive has an internal table index and file checksums.

The archive's source manifest links the
[CycPept-PAMPA snapshot](https://raw.githubusercontent.com/akiyamalab/cycpeptmp/main/desc/peptide_used.csv)
with its verified SHA-256 and identifies PubChem assays
[AID884](https://pubchem.ncbi.nlm.nih.gov/bioassay/884) and
[AID891](https://pubchem.ncbi.nlm.nih.gov/bioassay/891) for the nominal 1 μM
transfer analysis. The frozen analysis panel and adjudicated labels have a
separate provenance scope from the public assay records.

The table index identifies S57B and S61A as author-archive worksheets. Their
companion result tables are included. Molecule-level prediction banks,
compound ranking records and assay-pair records are held in the author archive
where available. Some original historical fits and plotting inputs are
incompletely archived. The public score tables support numerical replay at
the candidate, fold, pathway, and summary levels described in the archive.
