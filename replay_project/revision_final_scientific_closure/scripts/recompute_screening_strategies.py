"""Compare locked selectors with separate historical and coherent-refit banks."""
from functools import lru_cache
import json
import sys
from pathlib import Path

FINAL=Path(__file__).resolve().parents[1]
BATCH=FINAL.parent/"revision_batch02_decision_validation"
sys.path.insert(0,str(BATCH/"code"))

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import average_precision_score,roc_auc_score

from cyp_cache import ROOT, OUT, TASKS, REPS, REPLAY
from replay_decisions import model_panel, panel_support, KSET, BUDGET, MS

def early_scores(y,pr,budget,alpha=20):
    n=len(y)
    pos=int(y.sum())
    neg=n-pos
    exp=np.exp(-alpha*np.arange(1,n+1)/n)
    low,high=exp[neg:].sum(),exp[:pos].sum()
    ys=y[pr]
    bedroc=(ys@exp-low)/(high-low)
    hits=ys[:,:budget].sum(axis=1)
    return hits,bedroc

def actual_metrics(score,y,ids,budget):
    ranks=np.lexsort((ids,-score))
    hit=int(y[ranks[:budget]].sum())
    p=float(y.mean())
    return (float(roc_auc_score(y,score)),float(average_precision_score(y,score)),hit,hit/budget,
            hit/int(y.sum()),hit/(budget*p),tuple(ranks[:budget]))

def develop_rules(t,r,inner,nn,bs):
    shapes=(30,3,32)
    criteria={}
    with np.load(OUT/f"{t}_design.npz") as d:
        labels=d["dev_y"]
        ids=d["dev_IDs"]
    refitroot=OUT/f"cyp_refits/{r}/{t}"
    files=list(refitroot.glob("*.npz"))
    innerfiles=[p for p in files if not p.name.startswith("0_")]
    if len(innerfiles)!=90:
        return None,None,None
    # Order by actual selection unit (split seed, model seed) and then validation fold.
    split_seeds=sorted({int(p.stem.split("_")[0]) for p in innerfiles})
    ordered=[(seed,m,fold) for seed in split_seeds for m in MS for fold in [1,2,3]]
    innerfiles=[refitroot/f"{seed}_{fold}_{model}.npz" for seed,model,fold in ordered]
    assert len(ordered)==90 and len(set(innerfiles))==90 and all(p.is_file() for p in innerfiles)
    checks=[]
    out=np.empty((90,32))
    ap=np.empty_like(out)
    fit_cost=np.empty((90,1))
    bed=np.empty_like(out)
    hit={b:np.empty_like(out) for b in bs}
    for u,p in enumerate(innerfiles):
        with np.load(p) as rfile:
            b=rfile["b"]
            pr=rfile["prob"]
            checks.append(float(rfile["max_inner_auc_drift"]))
            fit_cost[u,0]=rfile["elapsed"]
        y=labels[b]
        out[u]=[roc_auc_score(y,z) for z in pr]
        ap[u]=[average_precision_score(y,z) for z in pr]
        order=np.lexsort((np.broadcast_to(ids[b],pr.shape),-pr),axis=-1)
        for bu in bs:
            mapped=max(1,min(len(b),int(np.ceil(bu/nn*len(b)))))
            hit[bu][u],bed[u]=early_scores(y,order,mapped)
    refit=out.reshape(shapes)
    criteria["S0"]=refit.mean(axis=1)
    criteria["S1"]=ap.reshape(shapes).mean(axis=1)
    criteria["S3"]=bed.reshape(shapes).mean(axis=1)
    criteria["S4"]=refit.mean(axis=1)-0.5*refit.std(axis=1,ddof=1)
    for b in bs:
        criteria[f"S2_{b}"]=hit[b].reshape(shapes).mean(axis=1)
    full=[refitroot/f"0_0_{m}.npz" for m in MS]
    if all(p.exists() for p in full):
        pp=[]
        for p in full:
            with np.load(p) as f:
                pp.append(f["prob"])
        return criteria,np.array(pp),"coherent Linux refit bank"
    if max(checks)>1e-7 or r=="RDKit214":
        return None,None,None
    return criteria,None,"compatibility-verified frozen heldout bank"

def main():
    design=pd.read_csv(BATCH/"matched_path_validation.csv").query("design == 'original'")
    ds={(row.path_id,row.K):np.array(list(map(int,row.ids.split())))-1 for row in design.itertuples()}
    raw=[]
    tradeoffs=[]
    upper=np.triu_indices(28,1)

    @lru_cache(maxsize=32768)
    def shared_count(a,b):
        return len(set(a).intersection(b))
    for t in TASKS:
        for r in REPS:
            frame,p,inner=model_panel(t,r)
            mask=np.asarray(frame.primary_mask,dtype=bool)
            Y=frame.label.to_numpy()[mask]
            ids=frame.molecule_id.to_numpy()[mask]
            _,sim=panel_support(t,frame)
            ns=len(Y)
            qnew,newp,bank=develop_rules(t,r,inner,ns,BUDGET)
            observed=[("historical score/probability bank",p,{"S0":inner.mean(axis=1),"S4":inner.mean(axis=1)-0.5*inner.std(axis=1,ddof=1)})]
            if qnew is not None:
                observed.append((bank,p if newp is None else newp,qnew))
            for scope,prob,qs in observed:
                prob=prob[...,mask]
                methods=[s for s in qs if not s.startswith("S2")]+["S5","S6","S7"]
                if "S2_50" in qs:
                    methods.insert(2,"S2")
                @lru_cache(maxsize=None)
                def evaluate(members, ms, b):
                    selected=prob[ms,np.asarray(members)].mean(axis=0) if members else sim[mask]
                    return actual_metrics(selected,Y,ids,b)
                for k in KSET:
                    for b in BUDGET:
                        for s in methods:
                            ymetric=None
                            all_rank=[]
                            for u in range(30):
                                m=u%3
                                all_rank.clear()
                                for j in range(28):
                                    candidates=ds[j,k]
                                    if s=="S7":
                                        nplus=int(Y.sum())
                                        harmonic=np.sum(1/np.arange(1,ns+1))
                                        expected_ap=(harmonic+(nplus-1)/(ns-1)*(ns-harmonic))/ns
                                        values=(0.5,expected_ap,float(b*nplus/ns),nplus/ns,b/ns,1.,())
                                    else:
                                        if s=="S6":
                                            ix=()
                                        else:
                                            score=qs["S0" if s=="S5" else f"S2_{b}" if s=="S2" else s][u,candidates]
                                            ix=tuple(candidates[np.argsort(-score,kind="stable")[:3 if s=="S5" else 1]])
                                        values=evaluate(ix,m,b)
                                    if j==0:
                                        ymetric=values
                                    slots=js=None
                                    if s!="S7":
                                        intersect=len(set(values[-1]) & set(ymetric[-1]))
                                        slots=b-intersect
                                        js=intersect/(2*b-intersect)
                                    all_rank.append(tuple(sorted(values[-1])))
                                    raw.append((t,r,scope,k,b,s,u,j,*values[:-1],slots,js))
                                if s!="S7":
                                    amt=np.fromiter((shared_count(all_rank[i],all_rank[j]) for i,j in zip(*upper)),
                                                    dtype=int, count=len(upper[0]))
                                    tradeoffs.append((t,r,scope,k,b,s,u,float((b-amt).mean()),
                                                      float((amt/(2*b-amt)).mean())))
    columns=["task","representation","bank","K","budget","strategy","fold_model_condition","path_id",
             "roc_auc","average_precision","hits","precision","recall","enrichment_factor","changed_slots_vs_path0","jaccard_vs_path0"]
    rows=pd.DataFrame(raw,columns=columns)
    (FINAL/"results").mkdir(exist_ok=True)
    rows.to_csv(FINAL/"results/strategy_condition_metrics_corrected.csv",index=False)
    groups=["task","representation","bank","K","budget","strategy"]
    ss=rows.groupby(groups).agg(mean_roc_auc=("roc_auc","mean"),mean_average_precision=("average_precision","mean"),
        mean_hits=("hits","mean"),mean_precision=("precision","mean"),mean_recall=("recall","mean"),
        mean_enrichment_factor=("enrichment_factor","mean"),mean_changed_slots=("changed_slots_vs_path0","mean"),
        mean_jaccard=("jaccard_vs_path0","mean")).reset_index()
    variability=rows.groupby(groups+["fold_model_condition"]).hits.std(ddof=0).groupby(level=groups).mean().rename("mean_condition_path_hit_sd").reset_index()
    ss=ss.merge(variability,on=groups,validate="one_to_one")
    base=ss[ss.strategy=="S0"].drop(columns="strategy")
    compare=ss.merge(base[groups[:-1]+["mean_hits","mean_condition_path_hit_sd"]],on=groups[:-1],suffixes=("","_S0"),validate="many_to_one")
    compare["delta_mean_hits_vs_S0"]=compare.mean_hits-compare.mean_hits_S0
    compare["delta_path_hit_sd_vs_S0"]=compare.mean_condition_path_hit_sd-compare.mean_condition_path_hit_sd_S0
    pair=pd.DataFrame(tradeoffs,columns=groups+["fold_model_condition","mean_all_pair_changed_slots","mean_all_pair_jaccard"])
    compare=compare.merge(pair.groupby(groups,as_index=False)[["mean_all_pair_changed_slots","mean_all_pair_jaccard"]].mean(),
                          on=groups,how="left",validate="one_to_one")
    compare.to_csv(FINAL/"results/screening_strategy_recomputed.csv",index=False)
    print(compare.groupby(["bank","strategy"]).size().to_string(),flush=True)
if __name__=="__main__":
    main()
