# FZYC-Mol

Code for the canonical molecular-property candidate-selection audit and its known-utility simulation. The canonical runs use the locked 32-candidate order, scaffold-controlled splits, and held-out role assignments defined in the empirical protocol.

## Check the reference summaries

Run the following from the repository root with Python 3.12.

```bash
python scripts/check_release.py
```

The check verifies the bundled file hashes and recomputes the reported aggregate
decomposition, reversal counts, and screening contrasts from frozen statistics.
The version mapping, strict-reference summary, and simulation scenario means are
in [results/](results/). See [data/](data/README.md) for the source snapshots and terms.
The [paper experiment data archive](data/paper_experiment_data.zip) includes the
historical nine-endpoint candidate scores and the submission's supplementary
experiment tables. Its table index records the scope and available levels of replay.

## Run the simulation and refit the canonical models

Install the study dependencies in a Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python replay_project/revision_batch01_core_validation/code/simulation_truth.py
python scripts/fetch_inputs.py --source-manifest data/source_manifest.csv --destination replay_project/revision_batch01_core_validation/inputs/raw
python replay_project/revision_batch01_core_validation/code/dataset_audit.py
python replay_project/revision_batch01_core_validation/code/refit_canonical.py --mode strict --workers 1
python replay_project/revision_batch01_core_validation/code/refit_canonical.py --mode nested --workers 1
python replay_project/revision_batch01_core_validation/code/summarize_refits.py
```

The fetcher verifies the exact source bytes for all nine canonical endpoints. The manifest selects the matching original or tabular Dataverse export for each file. If a provider export differs, place the matching snapshot at the listed filename and rerun the fetcher with `--existing-only`. For a partial training run, add `--tasks esol --seeds 11` to the nested refit command. The selected model and score files are produced under `replay_project/revision_batch01_core_validation/inputs/refits`.

## Replay the screening analysis

The repository includes the OpenADMET source snapshots, the fixed path design, and per-condition screening statistics. The release check uses those statistics to recompute screening means and contrasts. To recalculate screening and ranking metrics at the molecule level, first merge the matching prediction banks, split files, and index tables from the author evidence archive into the existing `replay_project/` directory, preserving its paths. Use a disposable copy for this replay so molecule-level outputs stay local.

```bash
python replay_project/revision_final_scientific_closure/scripts/recompute_screening_strategies.py
```
