"""Independently check the extracted release's hash inventory and core arithmetic."""
import csv
from hashlib import file_digest
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def read(name):
    with (ROOT/"results"/f"{name}.csv").open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))

def verify():
    files={}
    for line in (ROOT/"MANIFEST.sha256").read_text().splitlines():
        h,p=line.split("  ",1)
        rel=Path(p)
        assert not rel.is_absolute() and ".." not in rel.parts and rel not in files
        files[rel]=h
    for rel,digest in files.items():
        with (ROOT/rel).open("rb") as stream:
            assert file_digest(stream,"sha256").hexdigest()==digest,rel
    max_residual=0.
    units=read("final_main_decomposition")
    pair={}
    for row in units:
        a,b,c=(float(row[k]) for k in ["Ginv","Gavail","Gdep"])
        max_residual=max(max_residual,abs(a-b-c))
        if int(row["K"]) in (4,32):
            key=tuple(row[x] for x in ("cohort","dataset","seed","fold"))
            pair.setdefault(key,{})[int(row["K"])]=(a,float(row["selected_utility"]))
    assert len(units)==2148 and len(pair)==537 and max_residual<1e-12
    for d in pair.values():
        assert abs(d[32][0]-d[4][0]-(d[4][1]-d[32][1]))<1e-12
    seeds=read("final_seed_level_statistics")
    val={(row["dataset"],row["component"]):float(row["mean"]) for row in seeds if row["cohort"]=="uniform_cleanup_refit"}
    names={key[0] for key in val}
    assert sum(val[n,"Delta_inv"] < -1e-12 for n in names)==7
    assert sum(abs(val[n,"Delta_avail"])>abs(val[n,"Delta_dep"]) and val[n,"Delta_avail"]*val[n,"Delta_dep"]<0 for n in names)==5
    t=read("reversal_concentration_analysis")
    d={(float(r["auc_threshold"]),int(r["hit_threshold"])):[] for r in t}
    for r in t:
        d[float(r["auc_threshold"]),int(r["hit_threshold"])].append(r)
    for k,count,concentrated in [((1e-12,1),11549,7135),((.005,3),3002,2723)]:
        rows=d[k]
        assert len(rows)==8
        assert sum(int(r["all_pairs"]) for r in rows)==90720
        assert sum(int(r["reversed"]) for r in rows)==count
        assert sum(int(r["reversed"]) for r in rows if r["task"]=="CYP3A4_TDI" and r["representation"]=="RDKit214")==concentrated
    s=[r for r in read("screening_strategy_final_results") if r["bank"]=="coherent Linux refit bank"
       and r["budget"]=="50" and r["K"] in {"8","16"} and r["strategy"]=="S5"]
    assert len(s)==8 and all(float(r["delta_mean_hits_vs_S0"])>0 and float(r["delta_path_hit_sd_vs_S0"])<0 for r in s)
    case=read("representative_case_reconciliation")[0]
    assert tuple(int(case[k]) for k in ["n__entered","n__exited","n__shared","label__shared","hits_before","hits_after"])==(12,12,38,33,40,45)
    print(json.dumps({"files_verified":len(files),"fold_gap_rows":len(units),"units_with_exact_cancellation":len(pair),
                      "strict_reversals":3002,"strategy_checks":len(s),"decision":"PASS"},indent=2))
if __name__=="__main__":
    verify()
