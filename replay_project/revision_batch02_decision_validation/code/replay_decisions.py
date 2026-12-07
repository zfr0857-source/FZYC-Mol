"""CYP matched-path replay, ranking ledger and dependence-preserving resampling."""
from itertools import combinations
import json
from pathlib import Path
import csv
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from cyp_cache import ROOT, OUT, BASE, REPLAY, M5, REPS, TASKS, sha

LOCK=json.loads((ROOT/"protocols/decision_v1.json").read_text())
BUDGET=LOCK["budget"]
MS=[2027,2029,2039]
KSET=[4,8,16,32]
YL,YR=np.triu_indices(28,1)
MASKS=("primary","measurable","official")

def design():
    d=pd.read_csv(REPLAY/"prefix_manifest.csv")
    family=pd.read_csv(REPLAY/"Morgan512_registry.csv").set_index("candidate_id").family
    paths={(int(row.path_id),int(row.K)):np.asarray(json.loads(row.sorted_member_ids),dtype=int)-1 for row in d.itertuples()}
    assert len(paths)==112
    core=set(paths[0,4])
    original=paths.copy()
    marginal={}
    for k in KSET:
        m=np.array([paths[p,k] for p in range(28)])
        marginal[k]=np.bincount(m.flatten(),minlength=32)
    validation=[]
    designs={"original":original}
    for seed in LOCK["matched_path_extra_seeds"]:
        rng=np.random.default_rng(seed)
        perm=np.arange(32)
        for f in family.unique():
            idx=np.asarray([i for i in range(32) if family[i+1]==f and i not in core])
            perm[idx]=rng.permutation(idx)
        designs[str(seed)]={p:np.sort(perm[m]) for p,m in paths.items()}
    jaccard,co=[],[]
    for name,ds in designs.items():
        for k in KSET:
            members=np.asarray([ds[p,k] for p in range(28)])
            assert np.array_equal(np.bincount(members.flatten(),minlength=32),marginal[k])
            mem=(members[:,:,None]==np.arange(32)[None,None,:]).any(axis=1)
            counts=mem.astype(int).T@mem.astype(int)
            co.extend(dict(design=name,K=k,candidate_a=i+1,candidate_b=j+1,paths=int(counts[i,j]))
                      for i in range(32) for j in range(32))
            for p0,p1 in zip(YL,YR):
                jaccard.append((name,k,p0,p1,float((mem[p0]&mem[p1]).sum()/(mem[p0]|mem[p1]).sum())))
            for p,row in enumerate(members):
                actual=set(row)
                assert core<=actual and len(actual)==k
                assert k==4 or set(ds[p,k//2])<=actual
                if k==32:
                    assert actual==set(range(32))
                fam=family.loc[row+1].value_counts()
                assert tuple(int(fam[f]) for f in ("linear","bagging","boosting"))==(k//4,k//4,k//2)
                validation.append(dict(design=name,path_id=p,K=k,ids=" ".join(map(str,row+1)),
                        linear=k//4,bagging=k//4,boosting=k//2,nesting=True,marginals=True,
                        tie_rule="original_id_ascending"))
    pd.DataFrame(validation).to_csv(ROOT/"matched_path_validation.csv",index=False)
    pd.DataFrame(co).to_csv(ROOT/"path_cooccurrence_matrix.csv",index=False)
    pd.DataFrame(jaccard,columns=["design","K","path_a","path_b","member_Jaccard"]).to_csv(ROOT/"path_member_jaccard.csv",index=False)
    return designs

def model_panel(task,rep):
    p=pd.read_parquet(REPLAY/f"{rep}_predictions.parquet")
    p=p[p.task==task]
    frame=pd.read_csv(OUT/f"{task}_test_index.csv").sort_values("molecule_id").reset_index(drop=True)
    p=p.pivot(index=["model_seed","candidate_id"],columns="molecule_id",values="probability")
    p=p.reindex(pd.MultiIndex.from_product([MS,range(1,33)]),axis=0).reindex(frame.molecule_id,axis=1)
    assert p.shape==(96,len(frame)) and np.isfinite(p.to_numpy()).all()
    i=pd.read_csv(REPLAY/f"{rep}_inner.csv")
    i=i[i.task==task]
    scores=i.pivot(index=["split_seed","model_seed","inner_fold"],columns="candidate_id",values="inner_roc_auc").sort_index()
    assert scores.shape==(90,32) and not scores.isna().any().any()
    scores=scores.to_numpy().reshape(30,3,32)
    return frame,p.to_numpy().reshape(3,32,len(frame)),scores

def scalar_auc(y,s):
    pos=y==1
    n=pos.sum()
    return (rankdata(s,axis=-1)[...,pos].sum(axis=-1)-n*(n+1)/2)/(n*(len(y)-n))

def metric_bank(frame,p,mask):
    yy=frame.label.to_numpy(dtype=np.int64)[mask]
    prob=p[...,mask]
    ids=frame.molecule_id.to_numpy()[mask]
    auc=scalar_auc(yy,prob)
    ranking=np.lexsort((np.broadcast_to(ids,prob.shape),-prob),axis=-1)
    positives=np.cumsum(yy[ranking],axis=-1)
    return auc,ranking,positives,yy,prob,ids

def choices(scores,paths,k):
    m=np.array([paths[p,k] for p in range(28)])
    winners=np.take_along_axis(m[None,...],scores[:,m].argmax(axis=2)[...,None],axis=2)[...,0]
    if k in (4,32):
        assert (winners==winners[:,[0]]).all()
    return winners

def pairs(m):
    return m[:,YR]-m[:,YL]

def tally(A,H,t=1e-12,h=1):
    ok=(abs(A)>t)&(abs(H)>=h)
    reverse=ok&(np.sign(A)!=np.sign(H))
    return len(A.ravel()),int(ok.sum()),int(reverse.sum())

def panel_support(task,df):
    c=pd.read_csv(M5/"tables/M5R_shared_bootstrap_molecule_clusters.csv").drop_duplicates("molecule_id")
    c=c.set_index("molecule_id").reindex(df.molecule_id)
    assert not c.cluster.isna().any()
    with np.load(OUT/f"{task}_design.npz") as d:
        x=d["test_Morgan512"].astype("float32")
        train=d["train_Morgan512"][d["dev_y"]==1].astype("float32")
    ip=x@train.T
    den=x.sum(axis=1)[:,None]+train.sum(axis=1)[None,:]-ip
    return c,np.max(np.divide(ip,den,out=np.zeros_like(ip),where=den>0),axis=1)

def make_ledger(ledger,index,task,rep,k,b,select,ranking,fh,labels,probs,ids,support,clusters,interval_rows):
    seeds=sorted(pd.read_csv(REPLAY/f"{rep}_inner.csv",usecols=["split_seed"]).split_seed.unique())
    seen=set()
    single={}
    for i,m in enumerate(MS):
        for j in range(32):
            p=ranking[i,j]
            rank=np.empty(len(p),dtype=int)
            rank[p]=np.arange(1,len(p)+1)
            single[(i,j)]=(rank,set(p[:b]))
    ja=np.empty((30,378),dtype=float)
    for u in range(30):
        i=u%3
        for ij,(p,q) in enumerate(zip(YL,YR)):
            a,c=int(select[u,p]),int(select[u,q])
            key=f"{task}|{rep}|{MS[i]}|{b}|{a+1}|{c+1}"
            ar,at=single[(i,a)]
            cr,ct=single[(i,c)]
            common,entered,exited=at&ct,ct-at,at-ct
            ja[u,ij]=len(common)/len(at|ct)
            epos=int(labels[np.array(sorted(entered),dtype=int)].sum())
            xpos=int(labels[np.array(sorted(exited),dtype=int)].sum())
            expected=int(fh[i,c,b-1]-fh[i,a,b-1])
            assert expected==epos-xpos and len(entered)==len(exited)
            index.writerow([task,rep,k,b,seeds[u//3],MS[i],int(p),int(q),key,len(entered),epos,xpos,expected,ja[u,ij]])
            if key in seen or key in interval_rows:
                continue
            seen.add(key)
            for state,selected in [("entered",entered),("exited",exited),("shared",common)]:
                for x in sorted(selected):
                    ledger.writerow([key,state,ids[x],int(labels[x]),int(ar[x]),int(cr[x]),probs[i,a,x],
                        probs[i,c,x],support[x],clusters.iloc[x].scaffold,clusters.iloc[x].parent_group,
                        "OpenADMET operational TDI, official boolean, primary mask"])
    interval_rows.update(seen)
    return ja

def weighted_bank(p,y,clusters,b):
    """Fixed-bank utility on bootstrap presence/weight without duplicate bench slots."""
    n=len(y)
    flat=p.reshape(-1,n)
    order=np.argsort(flat,axis=1,kind="stable")
    asc=np.take_along_axis(flat,order,axis=1)
    pos=np.arange(n)[None,:]
    groupstart=np.column_stack([np.ones(len(flat),bool),np.diff(asc,axis=1)!=0])
    starts=np.maximum.accumulate(np.where(groupstart,pos,0),axis=1)
    groupend=np.column_stack([np.diff(asc,axis=1)!=0,np.ones(len(flat),bool)])
    ends=np.minimum.accumulate(np.where(groupend,pos+1,n)[:,::-1],axis=1)[:,::-1]
    des=np.argsort(-flat,axis=1,kind="stable")
    y_asc=y[order]
    y_des=y[des]
    so=clusters[order]
    sd=clusters[des]
    def evaluate(w):
        wt=w[so]
        neg=wt*(1-y_asc)
        negpre=np.column_stack([np.zeros(len(flat)),np.cumsum(neg,axis=1)])
        lo=np.take_along_axis(negpre,starts,axis=1)
        hi=np.take_along_axis(negpre,ends,axis=1)
        wp=wt*y_asc
        auc=(wp*(lo+hi)/2).sum(axis=1)/(wp.sum(axis=1)*neg.sum(axis=1))
        eligible=w[sd]>0
        hits=(eligible & (eligible.cumsum(axis=1)<=b)&(y_des==1)).sum(axis=1)
        return auc.reshape(3,32),hits.reshape(3,32)
    return evaluate

def bootstrap(task, frame, panels, clusters):
    simulation=LOCK["bootstrap"]
    shared_cluster=pd.factorize(clusters.cluster,sort=True)[0]
    n=1+shared_cluster.max()
    rng=np.random.default_rng(np.random.SeedSequence([simulation["seed"],TASKS.index(task)]))
    values=[]
    for name in ["shared_scaffold_weighted_bootstrap","80pct_scaffold_subsample"]:
        out=np.empty((simulation["replicates"],4))
        for u in range(len(out)):
            if name=="shared_scaffold_weighted_bootstrap":
                weights=np.bincount(rng.integers(n,size=n),minlength=n)
            else:
                weights=np.zeros(n,dtype=int)
                weights[rng.choice(n,int(np.ceil(n*.80)),replace=False)]=1
            column=0
            for bank,selection_pair in panels:
                A,H=bank(weights)
                for sel in selection_pair:
                    m=np.arange(30)%3
                    dag=pairs(A[m[:,None],sel])
                    dh=pairs(H[m[:,None],sel])
                    out[u,column]=tally(dag,dh)[2]/dag.size
                    column+=1
        assert np.isfinite(out).all()
        values.append((name,out))
    return values

def main():
    designs=design()
    records,thresholds,case,pathsens,uncert=[],[],[],[],[]
    d_boot={}
    file1=ROOT/"molecule_entry_exit_ledger.csv"
    file2=ROOT/"ledger_comparison_index.csv"
    with file1.open("w",newline="") as lf, file2.open("w",newline="") as of:
        l=csv.writer(lf);ind=csv.writer(of)
        l.writerow(["ranking_pair_key","state","molecule_id","label","rank_a","rank_b","score_a","score_b","nearest_train_positive_tanimoto","scaffold","parent_group","label_source_definition"])
        ind.writerow(["task","representation","K","budget","split_seed","model_seed","path_a","path_b","ranking_pair_key","entered_slots","entered_positive","exited_positive","delta_hits","jaccard"])
        for task in TASKS:
            use_boot=[]
            for rep in REPS:
                df,prob,inner=model_panel(task,rep)
                masks={"primary":df.primary_mask.to_numpy(dtype=bool),
                       "measurable":df.measurable_mask.to_numpy(dtype=bool),"official":np.ones(len(df),dtype=bool)}
                cl,support=panel_support(task,df)
                u_ind=np.arange(30)%3
                original={k:choices(inner.mean(axis=1),designs["original"],k) for k in KSET}
                active=masks["primary"]
                ledger_seen=set()
                use_boot.append((weighted_bank(prob[...,active],df.label.to_numpy()[active],
                                pd.factorize(cl.cluster,sort=True)[0][active],50),[original[8],original[16]]))
                for name in MASKS:
                    mask=masks[name]
                    auc,ranks,hits,yy,pp,ids=metric_bank(df,prob,mask)
                    for k in [8,16]:
                        sel=original[k]
                        A=pairs(auc[u_ind[:,None],sel])
                        for b in BUDGET:
                            # All masks retain at least 100 distinct identities.
                            H=pairs(hits[u_ind[:,None],sel,b-1])
                            n,n_both,n_rev=tally(A,H)
                            rr=dict(task=task,representation=rep,K=k,mask=name,budget=b,compared=n,both_changed=n_both,
                                    reversals=n_rev,rate=n_rev/n,conditional_rate=n_rev/n_both,mean_abs_hits=np.abs(H).mean())
                            if name=="primary":
                                J=make_ledger(l,ind,task,rep,k,b,sel,ranks,hits,yy,pp,ids,support[mask],cl[mask],ledger_seen)
                                rr["equal_hits_different_list_count"]=int(((H==0)&(J<1)).sum())
                                rr["mean_changed_slots"]=float((b*(1-J)/(1+J)).mean())
                                found=np.argwhere((A < -1e-12)&(H > 0))
                                if len(found):
                                    ti,g=found[0]
                                    case.append(dict(task=task,representation=rep,K=k,budget=b,selector_index=int(ti),
                                                     path_a=int(YL[g]),path_b=int(YR[g]),delta_auc=A[ti,g],delta_hits=H[ti,g]))
                            records.append(rr)
                            for at in LOCK["auc_thresholds"]:
                                for ht in LOCK["hit_thresholds"]:
                                    n,ns,nr=tally(A,H,t=at,h=ht)
                                    thresholds.append(dict(task=task,representation=rep,K=k,mask=name,budget=b,auc_threshold=at,
                                       hit_threshold=ht,all_pairs=n,eligible=ns,reversed=nr,
                                       unconditional=nr/n,conditional=nr/ns if ns else None))
                auc,_,hits,_,_,_=metric_bank(df,prob,active)
                for label,ds in designs.items():
                    for k in KSET:
                        sel=choices(inner.mean(axis=1),ds,k)
                        A=pairs(auc[u_ind[:,None],sel])
                        H=pairs(hits[u_ind[:,None],sel,49])
                        n,ns,nr=tally(A,H)
                        pathsens.append(dict(task=task,representation=rep,design=label,K=k,all_pairs=n,both_changed=ns,
                            reversed=nr,rate=nr/n,mean_abs_hits=float(np.abs(H).mean()),
                            mean_path_auc_sd=float(np.std(auc[u_ind[:,None],sel],axis=1).mean())))
            if "--bootstrap" in __import__("sys").argv:
                d_boot[task]=bootstrap(task,df,use_boot,cl)
    point=pd.DataFrame(records)
    point.to_csv(ROOT/"replayed_operational_reversals.csv",index=False)
    pd.DataFrame(thresholds).to_csv(ROOT/"reversal_threshold_sensitivity.csv",index=False)
    pd.DataFrame(case).to_csv(ROOT/"frozen_rule_molecule_case_index.csv",index=False)
    pd.DataFrame(pathsens).to_csv(ROOT/"matched_path_sensitivity.csv",index=False)
    obs=point[(point["mask"]=="primary")&(point.budget==50)].copy()
    if d_boot:
        for index in (0,1):
            method = d_boot[TASKS[0]][index][0]
            draws=np.column_stack([d_boot[t][index][1] for t in TASKS])
            points=obs.rate.to_numpy()
            lo,hi=np.quantile(draws,[.025,.975],axis=0)
            radius=np.quantile(abs(draws-points).max(axis=1),.95)
            for i,r in enumerate(obs.to_dict("records")):
                uncert.append(dict(**r,method=method,replicates=len(draws),pointwise_lower=lo[i],pointwise_upper=hi[i],
                    simultaneous_lower=max(0,points[i]-radius),simultaneous_upper=min(1,points[i]+radius),
                    simultaneous_max_deviation_radius=radius,training_uncertainty_included=False))
        pd.DataFrame(uncert).to_csv(ROOT/"dependence_aware_uncertainty.csv",index=False)
    selected=obs.query("task=='CYP3A4_TDI' and representation=='RDKit214'")
    summary=dict(n=int(obs.compared.sum()),both=int(obs.both_changed.sum()),reversals=int(obs.reversals.sum()),
                 concentration=float(selected.reversals.sum()/obs.reversals.sum()),source_probability_level=True)
    (ROOT/"logs/operational_replay_receipt.json").write_text(json.dumps(summary,indent=2)+"\n")
    assert (summary["n"],summary["both"],summary["reversals"])==(90720,50536,11549), summary
    print(summary,flush=True)
if __name__=="__main__":
    main()
