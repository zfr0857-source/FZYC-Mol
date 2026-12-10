"""Run frozen native Morgan-32 configurations with canonical, disjoint role assignments."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"inputs/release_r12_9/paper43_completion/scripts/run_expanded_nested_candidate_pool_20260621.py"
spec = importlib.util.spec_from_file_location("released_runner", SRC)
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)
PROTOCOL = ROOT/"protocols/empirical_v1.json"
CFG = json.loads(PROTOCOL.read_text())
TASKS = json.loads((ROOT/"inputs/FZYC-Mol/manifests/dataset_registry.json").read_text())
NAMES = CFG["endpoints_priority"]+["clintox","esol","freesolv","tdc_hia_hou","tdc_caco2_wang"]
MODEL_DIR = ROOT/"inputs/refits"
LOCK_SHA = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()

def components(groups, parents):
    roots = np.arange(len(groups))
    seen = {}
    def root(i):
        while roots[i]!=i:
            roots[i]=roots[roots[i]]
            i=roots[i]
        return i
    for i,(g,p) in enumerate(zip(groups,parents)):
        for key in (("scaffold", g), ("parent", p)):
            if key in seen:
                roots[root(i)]=root(seen[key])
            else:
                seen[key]=i
    return np.array([root(i) for i in range(len(groups))])

def validate(y, roles, task):
    for role in roles:
        if task=="classification":
            if set(np.unique(y[role])) != {0,1} or min(np.bincount(y[role].astype(int))) < 5:
                return False
        elif len(role)<20:
            return False
    return True

def make_groupsplits(y, group, task, seed, allow_archive):
    if allow_archive:
        folds, mode = orig.make_splits(y,group,task,3,seed)
        if not mode.endswith("fallback"):
            return folds
    if task=="classification":
        return orig.seeded_stratified_group_balanced(y,group,3,seed)
    return orig.seeded_scaffold_group_kfold(group,3,seed)

def learn(model, x, y, tr, seed):
    params = model.get_params(deep=False)
    updates = {p:1 for p in ("n_jobs","thread_count") if p in params}
    if "random_state" in params and params["random_state"] is None:
        updates["random_state"]=seed
    if updates:
        model.set_params(**updates)
    np.random.seed(seed)
    model.fit(x[tr],y[tr])
    return model

def run(job):
    mode, endpoint, seed = job
    t0 = time.monotonic()
    source = ROOT/f"inputs/cohorts/{endpoint}_canonical.csv"
    task = TASKS[endpoint]["task_type"]
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    out=MODEL_DIR/mode/endpoint/f"seed_{seed}"
    out.mkdir(parents=True,exist_ok=True)
    receipt=out/"receipt.json"
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old.get("cohort_sha256")==digest and old.get("protocol_sha256")==LOCK_SHA and old.get("complete"):
            return mode,endpoint,seed,"reused",old["fits"]
    frame=pd.read_csv(source)
    x,scaffold,keep=orig.featurize(frame.standardized_smiles)
    assert keep.all()
    y=frame.y.to_numpy()
    if task=="classification":
        y=y.astype(int)
    groups=components(scaffold,frame.parent_structure_id.to_numpy())
    outer=make_groupsplits(y,groups,task,seed,allow_archive=(mode=="nested"))
    if mode=="strict":
        # Position derives solely from deterministic role assignment.
        b,c,a=(f[1] for f in outer)
        outer=[(a,c)]
    else:
        b=np.array([],dtype=int)
    conditions, rows, nfits = [], [], 0
    for fold,(a,c) in enumerate(outer,1):
        assert not set(groups[a]) & set(groups[c])
        if len(b):
            assert not set(groups[b]) & (set(groups[a])|set(groups[c]))
        inner=make_groupsplits(y[a],groups[a],task,seed+fold,allow_archive=(mode=="nested"))
        ivals=[a[va] for _,va in inner]
        itrains=[a[tr] for tr,_ in inner]
        feasible=validate(y,[a,c,*ivals,*itrains,*([b] if len(b) else [])],task)
        conditions.append(dict(fold=fold,feasible=bool(feasible),n_A=len(a),n_B=len(b),n_C=len(c)))
        foldpath=out/f"fold_{fold}.npz"
        scorespath=out/f"fold_{fold}_scores.csv"
        if not feasible:
            continue
        preds, bp, aps = [], [], []
        for entry in orig.candidate_specs(task,seed):
            start=time.monotonic()
            j=entry["candidate_order"]
            m0=entry["model"]
            model_seed=seed
            vals=[]
            a_preds=[]
            for ifold,(itr,iva) in enumerate(zip(itrains,ivals),1):
                assert not set(groups[itr]) & set(groups[iva])
                m=learn(orig.clone(m0),x,y,itr,model_seed)
                nfits+=1
                score=orig.predict(m,x[iva],task)
                vals.append(orig.utility(y[iva],score,task))
                a_preds.append(score)
            m=learn(orig.clone(m0),x,y,a,model_seed)
            nfits+=1
            score=orig.predict(m,x[c],task)
            b_score=orig.predict(m,x[b],task) if len(b) else np.empty(0)
            preds.append(score)
            bp.append(b_score)
            aps.append(np.concatenate(a_preds))
            rows.append(dict(endpoint=endpoint,mode=mode,seed=seed,outer_fold=fold,
                   order=j,candidate=entry["candidate"],family=entry["family"],inner_A_mean=float(np.mean(vals)),
                   B_utility=orig.utility(y[b],b_score,task) if len(b) else np.nan,
                   C_utility=orig.utility(y[c],score,task),fit_seconds=time.monotonic()-start,
                   A_inner1=vals[0],A_inner2=vals[1],A_inner3=vals[2]))
        assert len(preds)==32
        np.savez_compressed(foldpath,A=a,B=b,C=c,scoring_rows_A=np.concatenate(ivals),A_prediction=np.array(aps),
           B_prediction=np.array(bp),C_prediction=np.array(preds),C_y=y[c],B_y=y[b],
           fold_of_A_score=np.repeat(np.arange(1,4),[len(s) for s in ivals]),input_sha256=digest,protocol_sha256=LOCK_SHA)
        pd.DataFrame([r for r in rows if r["outer_fold"]==fold]).to_csv(scorespath,index=False)
    evidence=dict(mode=mode,endpoint=endpoint,seed=seed,fits=nfits,complete=True,split_conditions=conditions,
                  protocol_sha256=LOCK_SHA,cohort_sha256=digest,elapsed_seconds=time.monotonic()-t0)
    receipt.write_text(json.dumps(evidence,indent=2)+"\n")
    return mode,endpoint,seed,"completed",nfits

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--mode",choices=["strict","nested"],required=True)
    parser.add_argument("--tasks",nargs="*",choices=NAMES,default=[])
    parser.add_argument("--seeds", nargs="+", type=int, choices=CFG["seeds"],
                        default=CFG["seeds"], help="Select locked seeds for a partial replay.")
    cmd=parser.parse_args()
    tasks=cmd.tasks or (CFG["endpoints_priority"] if cmd.mode=="strict" else NAMES)
    warnings.filterwarnings("ignore",message="X does not have valid feature names")
    missing = [task for task in tasks if not (ROOT / f"inputs/cohorts/{task}_canonical.csv").is_file()]
    if missing:
        parser.error(f"Run dataset_audit.py with the required raw inputs. Missing cohorts: {', '.join(missing)}")
    jobs = [(cmd.mode, task, seed) for task in dict.fromkeys(tasks) for seed in dict.fromkeys(cmd.seeds)]
    with ProcessPoolExecutor(max_workers=cmd.workers) as ex:
        fut={ex.submit(run,j):j for j in jobs}
        for f in as_completed(fut):
            try:
                print(*f.result(),flush=True)
            except Exception as err:
                print("FAILED",fut[f],repr(err),flush=True)
                raise

if __name__=="__main__":
    main()
