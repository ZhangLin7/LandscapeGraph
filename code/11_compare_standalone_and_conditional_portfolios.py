"""E11 exact land-cover portfolios and E12 conditional node-deletion portfolios.

Run from any directory. Existing E0–E10 inputs remain read-only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from math import factorial
from pathlib import Path
import platform
import sys
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from connectivity_portfolio_core import compact_graph, portfolio_curve, ACCELERATOR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "results" / "context_portfolios"
GRAPH = ROOT / "data" / "cache" / "graphs"
CACHE = OUT / "cache"
SEED = 20261021
VERSION = "E11_E12_v1"
BUDGETS = (0.005, 0.01, 0.02, 0.05)


def group_summary(values, groups, rng):
    frame = pd.DataFrame({"value": values, "group": groups}).dropna()
    group_values = frame.groupby("group").value.mean().to_numpy()
    if len(group_values) == 0:
        return {"effect": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "n_urtz": 0, "n_groups": 0, "urtz_median": np.nan}
    boot = np.median(rng.choice(group_values, (2000, len(group_values)), replace=True), axis=1)
    return {"effect": float(np.median(group_values)), "ci_low": float(np.quantile(boot,.025)),
            "ci_high": float(np.quantile(boot,.975)), "n_urtz": len(frame),
            "n_groups": len(group_values), "urtz_median": float(frame.value.median())}


def exact_shapley(v):
    phi = np.zeros(4)
    for i in range(4):
        for s in range(16):
            if s & (1 << i):
                continue
            k = s.bit_count()
            phi[i] += factorial(k)*factorial(3-k)/factorial(4)*(v[s | (1 << i)]-v[s])
    return phi


def run_e11(ids, groups, output):
    marginal = []
    choices = []
    checks = []
    observed = pd.read_csv(ROOT / "data" / "results" / "core"/"core_reconnection.csv")
    for pid in ids:
        with np.load(ROOT / "data" / "cache"/"e9_interactions"/f"patch_{pid}_interactions.npz") as z:
            midx = list(z["metrics"]).index("CorePC")
            v = z["observed_values"][midx]
        phi = exact_shapley(v)
        solitary = v[[1,2,4,8]] - v[0]
        last = v[15] - v[[14,13,11,7]]
        for i in range(4):
            marginal.append({"Patch_ID":pid, "overlap_group":groups[pid], "level":f"L{i+2}",
                             "context":"all_others", "standalone_gain":solitary[i],
                             "conditional_gain":last[i], "shapley":phi[i],
                             "retained_fraction":last[i]/solitary[i] if solitary[i]>1e-15 else np.nan})
            for j in range(4):
                if i == j:
                    continue
                gain = v[(1 << i) | (1 << j)]-v[1 << j]
                marginal.append({"Patch_ID":pid,"overlap_group":groups[pid],"level":f"L{i+2}",
                                 "context":f"L{j+2}","standalone_gain":solitary[i],
                                 "conditional_gain":gain,"shapley":phi[i],
                                 "retained_fraction":gain/solitary[i] if solitary[i]>1e-15 else np.nan})
        rankings = {"standalone": np.lexsort((np.arange(4),-solitary)),
                    "shapley":np.lexsort((np.arange(4),-phi))}
        conditional = []
        mask = 0
        for _ in range(4):
            eligible = [i for i in range(4) if not mask & (1 << i)]
            best = sorted(eligible, key=lambda i: (-(v[mask | (1 << i)]-v[mask]), i))[0]
            conditional.append(best)
            mask |= 1 << best
        rankings["conditional"] = conditional
        for k in (1,2,3):
            possible = [s for s in range(16) if s.bit_count() == k]
            best = sorted(possible,key=lambda s:(-v[s],s))[0]
            for strategy, ranking in rankings.items():
                selected = sum(1 << int(i) for i in ranking[:k])
                choices.append({"Patch_ID":pid,"overlap_group":groups[pid],"k":k,
                                "strategy":strategy,"selected_mask":selected,"optimal_mask":best,
                                "selected_gain":v[selected]-v[0],"optimal_gain":v[best]-v[0],
                                "regret":max(0.,v[best]-v[selected]),
                                "positive_regret":bool(v[best]-v[selected]>1e-10)})
        source = observed.loc[(observed.Patch_ID==pid)&(observed.subset_mask<16)].sort_values("subset_mask")
        checks.append({"Patch_ID":pid,"coalition_error":float(np.abs(source.CorePC.to_numpy()-v).max()),
                       "shapley_efficiency_error":abs(phi.sum()-(v[15]-v[0]))})
    m = pd.DataFrame(marginal)
    c = pd.DataFrame(choices)
    m.to_csv(output/"e11_conditional_marginals.csv",index=False)
    c.to_csv(output/"e11_exact_portfolio_choices.csv",index=False)
    pd.DataFrame(checks).to_csv(output/"e11_qa.csv",index=False)
    rng = np.random.default_rng(SEED)
    summary = []
    for (level,context),frame in m.groupby(["level","context"],sort=True):
        for metric in ("standalone_gain","conditional_gain","retained_fraction"):
            summary.append({"analysis":"marginal","level":level,"context":context,"metric":metric,
                            **group_summary(frame[metric],frame.overlap_group,rng)})
    for (k,strategy),frame in c.groupby(["k","strategy"],sort=True):
        for metric in ("regret","positive_regret"):
            summary.append({"analysis":"portfolio","k":k,"strategy":strategy,"metric":metric,
                            **group_summary(frame[metric].astype(float),frame.overlap_group,rng)})
    pd.DataFrame(summary).to_csv(output/"e11_summary.csv",index=False)
    if max(x["coalition_error"] for x in checks)>1e-10:
        raise ValueError("Existing coalition values do not match")
    print(f"E11 complete: {len(ids)} URTZs",flush=True)


def process_patch(pid, group, force, cache_dir):
    cache_file = cache_dir/f"patch_{pid}_portfolios.json"
    if cache_file.exists() and not force:
        saved=json.loads(cache_file.read_text(encoding="utf-8"))
        if saved.get("version")==VERSION:
            return pid
    start=time.perf_counter()
    adj,level,area,original,weight=compact_graph(GRAPH/f"patch_{pid}.npz")
    results=[]
    steps=[]
    max_path_error=0.
    initial=None
    for conditional in (False,True):
        strategy="conditional_density" if conditional else "static_density"
        curve,path,initial_loss,path_error=portfolio_curve(adj,level,area,original,weight,BUDGETS,conditional)
        if initial is None:
            initial=initial_loss
        for row in curve:
            row.update(Patch_ID=pid,overlap_group=group,strategy=strategy)
            results.append(row)
        for index,row in enumerate(path):
            row.update(Patch_ID=pid,strategy=strategy,selection_order=index+1)
            steps.append(row)
        max_path_error=max(max_path_error,path_error)
    with np.load(ROOT / "data" / "cache"/"node_leverage"/f"patch_{pid}_node_leverage.npz") as z:
        remap={int(value):index for index,value in enumerate(original)}
        compact=np.asarray([remap[int(value)] for value in z["original_node_index"]])
        e5_error=float(np.abs(initial[compact]-z["CorePC_loss"]).max(initial=0.))
        baseline_error=abs(results[0]["baseline_CorePC"]-float(z["baseline_CorePC"][0]))
    qa={"Patch_ID":pid,"n_nodes":len(level),"n_candidates":int((level>1).sum()),
        "e5_leverage_error":e5_error,"baseline_error":baseline_error,
        "conditional_path_scipy_error":max_path_error,
        "max_decomposition_error":max(row["decomposition_error"] for row in results),
        "min_duplicate":min(row["duplicate_loss"] for row in results),
        "min_emergent":min(row["emergent_loss"] for row in results),
        "max_budget_excess":max(row["used_area_m2"]-row["area_cap_m2"] for row in results),
        "runtime_seconds":time.perf_counter()-start}
    if max(e5_error,baseline_error,max_path_error)>1e-9:
        raise ValueError(f"Patch {pid}: failed fixed-core computation checks: {qa}")
    if qa["min_duplicate"] < -1e-9 or qa["min_emergent"] < -1e-9:
        raise ValueError(f"Patch {pid}: negative relation mass")
    payload={"version":VERSION,"results":results,"steps":steps,"qa":qa}
    temp=cache_file.with_suffix(".tmp")
    temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    temp.replace(cache_file)
    print(f"E12 {pid}: {qa['n_candidates']} candidates, {len(steps)} choices, {qa['runtime_seconds']:.2f}s",flush=True)
    return pid


def aggregate_e12(ids,output,cache_dir):
    results=[]
    steps=[]
    qa=[]
    for pid in ids:
        payload=json.loads((cache_dir/f"patch_{pid}_portfolios.json").read_text(encoding="utf-8"))
        results.extend(payload["results"])
        steps.extend(payload["steps"])
        qa.append(payload["qa"])
    r=pd.DataFrame(results)
    r.to_csv(output/"e12_portfolio_results.csv",index=False)
    pd.DataFrame(steps).to_csv(output/"e12_selected_nodes.csv",index=False)
    pd.DataFrame(qa).to_csv(output/"e12_qa.csv",index=False)
    pivot=r.pivot(index=["Patch_ID","overlap_group","budget_share"],columns="strategy",
                  values=["joint_loss","used_area_m2","duplicate_loss","emergent_loss"])
    paired=pivot.index.to_frame(index=False)
    for metric in ("joint_loss","used_area_m2","duplicate_loss","emergent_loss"):
        for strategy in ("static_density","conditional_density"):
            paired[f"{metric}_{strategy}"]=pivot[(metric,strategy)].to_numpy()
        paired[f"delta_{metric}"]=pivot[(metric,"conditional_density")].to_numpy()-pivot[(metric,"static_density")].to_numpy()
    paired["conditional_better"]=paired.delta_joint_loss>1e-10
    paired["conditional_worse"]=paired.delta_joint_loss< -1e-10
    paired.to_csv(output/"e12_paired_results.csv",index=False)
    rng=np.random.default_rng(SEED)
    summary=[]
    for budget,frame in paired.groupby("budget_share",sort=True):
        for metric in ("delta_joint_loss","joint_loss_static_density","joint_loss_conditional_density",
                       "delta_used_area_m2","conditional_better","conditional_worse"):
            summary.append({"budget_share":budget,"metric":metric,
                            **group_summary(frame[metric].astype(float),frame.overlap_group,rng)})
    for (budget,strategy),frame in r.groupby(["budget_share","strategy"],sort=True):
        for metric in ("solo_loss_sum","duplicate_loss","emergent_loss","used_budget_fraction","selected_count",
                       "initially_zero_selected_count"):
            summary.append({"budget_share":budget,"strategy":strategy,"metric":metric,
                            **group_summary(frame[metric],frame.overlap_group,rng)})
    pd.DataFrame(summary).to_csv(output/"e12_summary.csv",index=False)
    print(f"E12 complete: {len(ids)} URTZs; {len(results)} budget/strategy outcomes",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",choices=["e11","e12","all"],default="all")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--patch-id",type=int,action="append")
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--force",action="store_true")
    args=parser.parse_args()
    groups_frame=pd.read_csv(ROOT / "data" / "results" / "core"/"overlap_groups.csv")
    groups=dict(zip(groups_frame.Patch_ID.astype(int),groups_frame.overlap_group))
    ids=sorted(groups)
    if args.patch_id:
        ids=[pid for pid in ids if pid in args.patch_id]
    if args.limit:
        ids=ids[:args.limit]
    output=OUT if len(ids)==405 else OUT/"debug"
    cache_dir=output/"cache"
    cache_dir.mkdir(parents=True,exist_ok=True)
    metadata={"version":VERSION,"n_urtz":len(ids),"n_overlap_groups":len({groups[pid] for pid in ids}),
              "seed":SEED,"bootstrap":2000,"accelerator":ACCELERATOR,"python":platform.python_version(),
              "numpy":np.__version__,"pandas":pd.__version__,"argv":sys.argv[1:],
              "budgets":BUDGETS,"setting":"queen_a1000_c1","complete_cohort":len(ids)==405}
    (output/"run_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    if args.experiment in ("e11","all"):
        run_e11(ids,groups,output)
    if args.experiment in ("e12","all"):
        Parallel(n_jobs=args.jobs,backend="loky")(
            delayed(process_patch)(pid,groups[pid],args.force,cache_dir) for pid in ids)
        aggregate_e12(ids,output,cache_dir)


if __name__=="__main__":
    main()
