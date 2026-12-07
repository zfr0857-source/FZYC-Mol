"""Verify operational CYP inputs against frozen molecule, label, feature and role hashes."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/"revision_batch01_core_validation/inputs"
REPLAY=BASE/"empirical/replay_core/inputs"
M2=BASE/"op_m2"
M5=BASE/"op_m5"
OUT=ROOT/"inputs"
NAME_COL="Molecule_Name"
TASKS=["CYP3A4_TDI","CYP2D6_TDI"]
REPS=["Morgan512","RDKit214"]
sys.path[:0]=[str(M5/"scripts"),str(BASE/"FZYC-Mol/src")]
from descriptor_features import calculate_rows
from fzyc_mol.data.standardize import standardize_smiles
RDLogger.DisableLog("rdApp.*")
FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=512,includeChirality=False)

def ash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def sha(p):
    return hashlib.file_digest(p.open("rb"),"sha256").hexdigest()

def morgan(s):
    fp=FP.GetFingerprint(Chem.MolFromSmiles(s))
    out=np.zeros(512,dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp,out)
    return out

def parents(smiles):
    return [Chem.MolToInchiKey(Chem.MolFromSmiles(standardize_smiles(s)[0])).split("-")[0] for s in smiles]

def main():
    OUT.mkdir(exist_ok=True)
    train=pd.read_csv(BASE/"raw/cyp-challenge-TRAIN_TDI.csv").set_index(NAME_COL,verify_integrity=True)
    test=pd.read_csv(BASE/"raw/cyp-challenge-TEST-UNBLINDED_TDI.csv").set_index(NAME_COL,verify_integrity=True)
    f=pd.read_csv(M5/"protocol/M1R_inner_split_manifest.csv")
    source=pd.read_csv(M2/"reports/data_interface_hashes.csv").set_index("task")
    plan=pd.read_csv(M5/"protocol/M1R_unique_fit_plan.csv")
    frozen_test=pd.read_parquet(REPLAY/"Morgan512_predictions.parquet")
    rows, roles, identities=[],[],[]
    for task in TASKS:
        subset=f[f.task==task]
        a=subset[["train_export_row_zero_based","molecule_id"]].drop_duplicates().sort_values("train_export_row_zero_based")
        assert a.train_export_row_zero_based.to_list()==list(range(len(a))) and a.molecule_id.is_unique
        label_field=task.replace("_TDI","_is_TDI")
        dev=train.loc[a.molecule_id,["SMILES",label_field]].copy()
        assert not dev.isna().any().any()
        labels=dev[label_field].to_numpy(dtype=np.int64)
        IDs=a.molecule_id.to_numpy(dtype=str)
        assert ash(labels)==source.loc[task,"training_y_sha256"]
        assert ash(IDs)==source.loc[task,"training_id_sha256"]
        fm=np.stack([morgan(s) for s in dev.SMILES])
        assert ash(fm)==source.loc[task,"training_X_sha256"]
        fr,err=calculate_rows(dev.SMILES,IDs)
        checked_rdkit=0
        for (seed,fold),g in subset.groupby(["split_seed","inner_fold"]):
            left=g[g.role=="train"]
            right=g[g.role=="validation"]
            li=left.train_export_row_zero_based.to_numpy(dtype="<i8")
            ri=right.train_export_row_zero_based.to_numpy(dtype="<i8")
            assert np.array_equal(IDs[li],left.molecule_id.to_numpy(dtype=str))
            assert np.array_equal(IDs[ri],right.molecule_id.to_numpy(dtype=str))
            assert not np.intersect1d(li,ri).size
            expected=plan[(plan.task==task)&(plan.role=="inner")&(plan.split_seed.astype(str)==str(seed))&(plan.inner_fold==fold)]
            assert len(expected)==96
            assert set(expected.train_index_sha256)=={ash(li)} and set(expected.evaluation_index_sha256)=={ash(ri)}
            sta=json.loads((M5/f"preprocessing/{task}/inner/{seed}/{fold}/state.json").read_text())
            match=ash(fr[li])==sta["training_raw_X_sha256"]
            checked_rdkit+=match
            roles.append(dict(task=task,seed=seed,fold=fold,train_n=len(li),validation_n=len(ri),
                split_pass=True,rdkit_train_raw_feature_hash_pass=match,
                group_overlap=len(set(left.chemical_group)&set(right.chemical_group)),
                train_sha256=ash(li),validation_sha256=ash(ri)))
        t=frozen_test[frozen_test.task==task][["molecule_id","label","primary_mask","measurable_mask"]].drop_duplicates().sort_values("molecule_id")
        assert t.molecule_id.is_unique
        tv=test.loc[t.molecule_id,["SMILES",label_field]].copy()
        assert np.array_equal(t.label.to_numpy(dtype=int),tv[label_field].to_numpy(dtype=int))
        dev_parent=parents(dev.SMILES)
        hold_parent=parents(tv.SMILES)
        share=set(dev_parent)&set(hold_parent)
        for i,m in enumerate(t.molecule_id):
            identities.append(dict(task=task,molecule_id=m,parent_key=hold_parent[i],
               label=int(t.label.iloc[i]),primary_mask=bool(t.primary_mask.iloc[i]),
               measurable_mask=bool(t.measurable_mask.iloc[i]),development_parent_overlap=hold_parent[i] in share))
        assert len(set(IDs)&set(t.molecule_id))==0
        t["smiles"]=tv.SMILES.to_numpy()
        te_m=np.stack([morgan(s) for s in t.smiles])
        te_r,_=calculate_rows(t.smiles,t.molecule_id)
        np.savez_compressed(OUT/f"{task}_design.npz",dev_IDs=IDs,dev_y=labels,
                           train_Morgan512=fm,train_RDKit214=fr,
                           test_IDs=t.molecule_id.to_numpy(dtype=str),test_Morgan512=te_m,test_RDKit214=te_r)
        t.to_csv(OUT/f"{task}_test_index.csv",index=False)
        for rep in REPS:
            source_pred=REPLAY/f"{rep}_predictions.parquet"
            rows.append(dict(task=task,representation=rep,historical_model_bank="MR frozen 32",
                 role="heldout prediction + inner ROC-AUC",
                 source_pred=source_pred.name,source_pred_sha256=sha(source_pred),
                 official_source_train_rows=len(dev),test_records=len(t),
                 test_positive=int(t.label.sum()),primary_test_n=int(t.primary_mask.sum()),
                 holdout_molecule_id_overlap=0,holdout_parent_overlap=len(share),
                 same_parent_rows_primary=int(sum(checked in share and active for checked,active in zip(hold_parent,t.primary_mask))),
                 split_files_verified=30,dev_y_id_hash_pass=True,
                 training_feature_hash_pass=(rep=="Morgan512" or checked_rdkit==30),
                 rdkit_feature_role_checks=checked_rdkit,descriptor_errors=len(err),
                 archived_inner_probabilities_available=False,
                 archived_inner_auc_available=True,
                 admitted_for_new_selectors=len(share)==0 and (rep=="Morgan512" or checked_rdkit==30)))
    pd.DataFrame(rows).to_csv(ROOT/"candidate_prediction_cache_manifest.csv",index=False)
    pd.DataFrame(roles).to_csv(ROOT/"operational_CYP_inner_role_audit.csv",index=False)
    pd.DataFrame(identities).to_csv(ROOT/"operational_CYP_holdout_identity.csv",index=False)
    print(pd.DataFrame(rows)[["task","representation","holdout_parent_overlap","same_parent_rows_primary","rdkit_feature_role_checks","admitted_for_new_selectors"]].to_string(index=False))

if __name__=="__main__":
    main()
