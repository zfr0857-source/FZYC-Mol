"""Trace each source row through the released historical and written cleaning policies."""
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parents[1]
TAG = ROOT / "inputs/release_r12_9"
MAIN = ROOT / "inputs/FZYC-Mol"
sys.path.insert(0, str(MAIN/"src"))
from fzyc_mol.data.standardize import audit_cleaning_frame, standardize_smiles
RDLogger.DisableLog("rdApp.*")

FILES = {
    "esol": ("delaney-processed.csv", "smiles", "measured log solubility in mols per litre", "regression"),
    "freesolv": ("SAMPL.csv", "smiles", "expt", "regression"),
    "lipo": ("Lipophilicity.csv", "smiles", "exp", "regression"),
    "bbbp": ("BBBP.csv", "smiles", "p_np", "classification"),
    "bace": ("bace.csv", "mol", "Class", "classification"),
    "clintox": ("clintox.csv.gz", "smiles", "CT_TOX", "classification"),
    "tdc_caco2_wang": ("caco2_wang.tab", "Drug", "Y", "regression"),
    "tdc_hia_hou": ("hia_hou.tab", "Drug", "Y", "classification"),
    "tdc_pgp_broccatelli": ("pgp_broccatelli.tab", "Drug", "Y", "classification"),
}
MANUSCRIPT = {
    "esol": (1117,None), "freesolv": (642,None), "lipo": (4200,None),
    "bbbp": (1955,1494), "bace": (1512,690), "clintox": (1376,58),
    "tdc_caco2_wang": (904,None), "tdc_hia_hou": (578,500), "tdc_pgp_broccatelli": (1212,647),
}
ARCHIVE = {"esol":1128,"freesolv":642,"lipo":4200,"bbbp":2039,"bace":1513,"clintox":1480,
           "tdc_caco2_wang":906,"tdc_hia_hou":578,"tdc_pgp_broccatelli":1212}
SPEC = json.loads((MAIN/"manifests/dataset_registry.json").read_text())
RAW_META = pd.read_csv(MAIN/"manifests/data_manifest.csv").set_index("dataset")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def identities(smiles):
    if not isinstance(smiles, str):
        return None,None,None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None,None,None
    key = Chem.MolToInchiKey(mol) or None
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    parent = key.split("-")[0] if key else Chem.MolToSmiles(mol, isomericSmiles=False)
    return key, parent, scaffold

def legacy(frame, s, target, task, is_tdc):
    d = frame[[s,target]].rename(columns={s:"smiles",target:"y"}).copy()
    if is_tdc:
        # Tagged download_tdc_admet.normalize_tdc_frame uses canonical molecular strings.
        d["smiles"] = d.smiles.map(lambda sm: Chem.MolToSmiles(m) if isinstance(sm,str) and (m:=Chem.MolFromSmiles(sm)) else None)
    d["y"] = pd.to_numeric(d.y, errors="coerce")
    d = d.dropna(subset=["smiles","y"]).drop_duplicates("smiles")
    d = d.loc[d.smiles.map(lambda x: Chem.MolFromSmiles(x) is not None)].copy()
    if task=="classification":
        d["y"] = d.y.astype(int)
    d["source_row"] = d.index
    d["legacy_order"] = np.arange(len(d))
    return d.reset_index(drop=True)

def main():
    (ROOT/"inputs/cohorts").mkdir(exist_ok=True)
    aggregates, ledgers, conflicts, manifest, contracts = [], [], [], [], {}
    for endpoint, (filename, sm, tar, task) in FILES.items():
        p = ROOT/"inputs/raw"/filename
        version = SPEC[endpoint]["url"]
        known_raw = str(RAW_META.loc[endpoint,"local_raw_sha256"])
        info = dict(endpoint=endpoint,target_column=tar,task_type=task,source=version,
                    strict_policy="release standardize.py: Cleanup/largest/uncharge/isomeric, conflict exclude, regression mean")
        if endpoint=="clintox":
            info["excluded_target_column"] = "FDA_APPROVED"
            info["positive_definition"] = "CT_TOX=1; FDA_APPROVED is a separate task"
        if endpoint=="tdc_caco2_wang":
            info.update(target_definition="TDC stored effective permeability target (log(Papp) in archived manuscript)",
                        underlying_unit="cm/s per TDC ADMET benchmark documentation; verify original SI encoding",
                        log_base=None, unit_status="source-to-TDC transformation to verify; no assumed conversion")
        contracts[endpoint] = info
        doc_n, doc_p = MANUSCRIPT[endpoint]
        if not p.exists():
            aggregates.append(dict(endpoint=endpoint,status="raw_unavailable",document_n=doc_n,document_positive=doc_p,
                               archive_score_n=ARCHIVE[endpoint],source=version))
            manifest.append(dict(**info,status="unavailable",reference_run_admissible=False))
            continue
        with p.open("rb") as f:
            delimiter = "\t" if b"\t" in f.readline(512) and p.suffix != ".gz" else ","
        raw = pd.read_csv(p, sep=delimiter)
        assert {sm,tar} <= set(raw), (p,list(raw))
        canonical, events, summary = audit_cleaning_frame(raw,smiles_col=sm,target_col=tar,task_type=task)
        old = legacy(raw,sm,tar,task,endpoint.startswith("tdc_"))
        events = events.rename(columns={sm:"raw_smiles",tar:"raw_label"})
        events["source_molecule_id"] = raw[next((c for c in ("Drug_ID","CID","CMPD_CHEMBLID","Compound ID","name","Compound","num") if c in raw),sm)]
        events["endpoint"] = endpoint
        events["version"] = "source_snapshot_to_written_policy"
        events["raw_sha256"] = digest(p)
        events["legacy_kept"] = events.source_row.isin(old.source_row)
        events["legacy_model_label"] = events.source_row.map(old.set_index("source_row").y)
        events["revised_label"] = events.standardized_smiles.map(canonical.set_index("standardized_smiles").y)
        events.loc[events.action=="removed","revised_label"] = np.nan
        events["duplicate_count"] = events.groupby("standardized_smiles").source_row.transform("count")
        events["conflict"] = events.reason.eq("duplicate_label_conflict")
        keys = pd.DataFrame([identities(x) for x in events.standardized_smiles],columns=["inchikey","parent_structure_id","bemis_murcko"],index=events.index)
        events = pd.concat([events,keys],axis=1)
        if endpoint=="clintox":
            events["other_label_FDA_APPROVED"] = raw["FDA_APPROVED"]
        canonical = canonical.merge(keys.assign(standardized_smiles=events.standardized_smiles).dropna(subset=["standardized_smiles"]).drop_duplicates("standardized_smiles"),on="standardized_smiles",validate="one_to_one")
        canonical.to_csv(ROOT/f"inputs/cohorts/{endpoint}_canonical.csv",index=False)
        old.to_csv(ROOT/f"inputs/cohorts/{endpoint}_legacy.csv",index=False)
        pen = int(old.y.sum()) if task=="classification" else None
        can_pos = int(canonical.y.sum()) if task=="classification" else None
        same_target_rows = set(old.source_row)==set(canonical.source_row)
        by_row = canonical.set_index("source_row").reindex(old.source_row)
        same_structure_encoding = bool(same_target_rows and np.array_equal(old.smiles.to_numpy(),by_row.standardized_smiles.to_numpy()))
        same_label_by_row = bool(same_target_rows and np.array_equal(old.y.to_numpy(),by_row.y.to_numpy()))
        accepted_sha = digest(p) == known_raw
        migrated_sha = None
        if endpoint.startswith("tdc_"):
            n = old[["smiles","y"]].copy()
            # The released TDC file is the download-script intermediate, not the Dataverse transport.
            migrated_sha = hashlib.sha256(n.to_csv(index=False,lineterminator="\r\n").encode()).hexdigest()
        cohort_identity = same_target_rows and same_structure_encoding and same_label_by_row
        aggregates.append(dict(endpoint=endpoint,source=version,status="processed",raw_n=len(raw),document_n=doc_n,
            document_positive=doc_p,archive_score_n=ARCHIVE[endpoint],legacy_reconstructed_n=len(old),legacy_positive=pen,
            canonical_n=len(canonical),canonical_positive=can_pos,
            conflicting_rows=summary["duplicate_conflict_excluded"],duplicates_merged=summary["duplicate_consistent_merged"],
            invalid_smiles=summary["invalid_smiles"],raw_sha256=digest(p),released_raw_sha256=known_raw,
            raw_hash_match=accepted_sha,migrated_tdc_sha256=migrated_sha,tdc_intermediate_hash_match=migrated_sha==known_raw,
            legacy_removed_representative_rows=len(set(old.source_row)-set(canonical.source_row)),
            canonical_added_representative_rows=len(set(canonical.source_row)-set(old.source_row)),
            same_representative_identity=same_target_rows,same_smiles_encoding=same_structure_encoding,
            same_label_by_representative_row=same_label_by_row,same_legacy_canonical_cohort=cohort_identity))
        manifest.append(dict(**info,canonical_csv=f"inputs/cohorts/{endpoint}_canonical.csv",
              canonical_sha256=digest(ROOT/f"inputs/cohorts/{endpoint}_canonical.csv"),
              historical_csv=f"inputs/cohorts/{endpoint}_legacy.csv", source_sha256=digest(p),
              input_hash_matches_release=accepted_sha or migrated_sha==known_raw,
              comparison_version="canonical policy fixed in repository before review",
              rdkit_version=rdBase.rdkitVersion, canonical_n=len(canonical),canonical_positive=can_pos,
              historical_model_fit_reusable=cohort_identity))
        ledgers.append(events)
        conflicts.append(events.loc[events.conflict])
    pd.DataFrame(aggregates).to_csv(ROOT/"dataset_version_audit.csv",index=False)
    pd.concat(ledgers,ignore_index=True).to_csv(ROOT/"molecule_identity_ledger.csv",index=False)
    pd.concat(conflicts,ignore_index=True).to_csv(ROOT/"conflicting_label_audit.csv",index=False)
    (ROOT/"endpoint_label_contract.json").write_text(json.dumps(contracts,ensure_ascii=False,indent=2)+"\n")
    (ROOT/"canonical_dataset_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(pd.DataFrame(aggregates)[["endpoint","archive_score_n","legacy_reconstructed_n","canonical_n","canonical_positive","document_n","same_legacy_canonical_cohort"]].to_string(index=False))

if __name__=="__main__":
    main()
