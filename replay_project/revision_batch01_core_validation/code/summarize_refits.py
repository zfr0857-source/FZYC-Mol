"""Reconstruct held-out audit objects from the frozen role reruns."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
I=ROOT/"inputs/refits"
K=[4,8,16,32]
SEEDS=json.loads((ROOT/"protocols/empirical_v1.json").read_text())["seeds"]

def calculate(mode):
    receipts=[json.loads(p.read_text()) for p in I.glob(f"{mode}/*/seed_*/receipt.json")]
    received=pd.DataFrame(receipts)
    data=[]
    incomplete=[]
    for r in receipts:
        d=I/mode/r["endpoint"]/f"seed_{r['seed']}"
        records=[pd.read_csv(p) for p in d.glob("fold_*_scores.csv")]
        eligibility=all(c["feasible"] for c in r["split_conditions"])
        if mode=="nested" and not eligibility:
            incomplete.extend(records)
        else:
            data.extend(records)
    if incomplete:
        pd.concat(incomplete,ignore_index=True).to_csv(ROOT/"canonical_infeasible_seed_partial_candidate_scores.csv",index=False)
    if not data:
        return None
    scores=pd.concat(data,ignore_index=True)
    evidence=[]
    for endpoint,d in scores.groupby("endpoint"):
        for (seed,fold),v in d.groupby(["seed","outer_fold"]):
            v=v.sort_values("order")
            assert v.order.tolist()==list(range(1,33))
            c=v.C_utility.to_numpy()
            a=v.inner_A_mean.to_numpy()
            other=d[d.seed!=seed].groupby("order").C_utility.mean().to_numpy()
            methods={"R1":v.B_utility.to_numpy(),"R2":c} if mode=="strict" else {"R0_canonical":other,"R2":c}
            if mode=="strict" and len(other)==32:
                methods["cross_seed_C"] = other
            for method,b in methods.items():
                if len(b)!=32 or not np.isfinite(b).all():
                    continue
                j0=int(np.argmax(b))
                corr=float(spearmanr(b,c).statistic)
                for k in K:
                    j1=int(np.argmax(b[:k]))
                    j2=int(np.argmax(a[:k]))
                    total,avail,dep=c[j0]-c[j2],c[j0]-c[j1],c[j1]-c[j2]
                    assert abs(total-avail-dep)<1e-12
                    evidence.append(dict(dataset=endpoint,seed=seed,fold=fold,K=k,method=method,
                         n_seeds_with_scores=d.seed.nunique(),full_order=j0+1,prefix_order=j1+1,selection_order=j2+1,
                         full_candidate=v.candidate.iloc[j0],prefix_candidate=v.candidate.iloc[j1],
                         selected_candidate=v.candidate.iloc[j2],selected_utility=c[j2],
                         ref_to_C_spearman=corr,Ginv=total,Gavail=avail,Gdep=dep))
    out=pd.DataFrame(evidence)
    first=out[out.K==4].set_index(["dataset","method","seed","fold"])
    last=out[out.K==32].set_index(first.index.names)
    diff=last[["Ginv","Gavail","Gdep"]]-first[["Ginv","Gavail","Gdep"]]
    diff.columns=["Delta_inv","Delta_avail","Delta_dep"]
    assert np.max(np.abs(diff.Delta_inv-(first.selected_utility-last.selected_utility)))<1e-12
    paired=diff.groupby(level=["dataset","method","seed"]).mean().reset_index()
    orig=pd.read_csv(ROOT/"seed_level_reconciliation.csv")
    corr_cols=["Delta_inv","Delta_avail","Delta_dep"]
    p=paired.merge(orig[["dataset","seed",*corr_cols]],on=["dataset","seed"],suffixes=("","_historical"),validate="many_to_one")
    stats=[]
    for (endpoint,method),q in p.groupby(["dataset","method"]):
        v=out[(out.dataset==endpoint)&(out.method==method)]
        for col in corr_cols:
            vals=q[col].to_numpy()
            old=q[col+"_historical"].to_numpy()
            signs=lambda x: np.where(np.abs(x)<=1e-12,0,np.sign(x))
            stats.append(dict(dataset=endpoint,method=method,component=col,seeds_with_scores=len(vals),
                mean=vals.mean(),seed_min=vals.min(),seed_max=vals.max(),seed_q25=np.quantile(vals,.25),seed_q75=np.quantile(vals,.75),
                n_negative=int((signs(vals)<0).sum()),n_positive=int((signs(vals)>0).sum()),n_zero=int((signs(vals)==0).sum()),
                same_direction_historical=float((signs(vals)==signs(old)).mean()),
                unique_full_reference_identities=int(v.full_order.nunique()),
                mean_reference_to_C_spearman=float(v.ref_to_C_spearman.mean())))
    receipt_name="strict" if mode=="strict" else "canonical_nested"
    received.to_json(ROOT/f"{receipt_name}_fit_receipts.jsonl",orient="records",lines=True,force_ascii=False)
    out.to_csv(ROOT/("strict_reference_results.csv" if mode=="strict" else "canonical_nested_decomposition.csv"),index=False)
    p.to_csv(ROOT/f"{receipt_name}_seed_comparison.csv",index=False)
    pd.DataFrame(stats).to_csv(ROOT/f"{receipt_name}_endpoint_summary.csv",index=False)
    print(mode,received.groupby("endpoint").fits.agg(["count","sum"]).to_dict("index"))
    return out

if __name__=="__main__":
    import sys
    for mode in sys.argv[1:] or ["strict","nested"]:
        calculate(mode)
