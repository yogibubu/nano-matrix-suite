#!/usr/bin/env python3
"""Joint range/short-exchange study: same-state comparisons and training-only selection."""
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"docs/reports/tda_joint_range_exchange_20261022"
OLD=ROOT/"docs/reports/tda_long_range_exchange_20261022"
mean=lambda x:statistics.mean(x) if x else None


def main():
    frozen=json.loads((OUT/"frozen_pairs.json").read_text());rows=[];residuals=[];mineig=[];negative=[]
    for part in ("training","holdout"):
        for p in sorted((OUT/part).glob("*/result.json")):
            data=json.loads(p.read_text());old=json.loads((OLD/"cases"/data["case"]/"result.json").read_text())
            constant=next(t for t in old["trials"] if t["omega_bohr_inverse"]==0.)
            for trial in data["trials"]:
                residuals.append(trial["max_residual_hartree"]);mineig.append(trial["gamma_k_min_eigenvalue_hartree"])
                if trial["negative_root_count"]:negative.append(dict(case=data["case"],label=trial["label"],count=trial["negative_root_count"]))
            for t in data["targets"]:
                c=next(x for x in constant["targets"] if x["metadata_index"]==t["metadata_index"])
                row=dict(case=data["case"],partition=part,system=data["case"].rsplit("_",1)[0],
                    method="PBE0" if data["case"].endswith("pbe0") else "B3LYP",
                    target=t["metadata_index"],family=t["family"],state=t["state"],tbe_ev=t["tbe_ev"],
                    original_error_ev=t["baseline_error_ev"],constant_09_error_ev=c["error_ev"],predictions={})
                for trial in data["trials"]:
                    pred=next(x for x in trial["targets"] if x["target"]==t["metadata_index"])
                    if pred["resolved"]:row["predictions"][trial["label"]]=pred
                rows.append(row)
    metrics={}
    for spec in frozen["specs"]:
        label=spec["label"];entry=dict(**spec)
        for part in ("training","holdout"):
            sample=[x for x in rows if x["partition"]==part and label in x["predictions"]]
            def metric(sub):
                molecules={x["system"] for x in sub}
                return dict(n=len(sub),mae_ev=mean([abs(x["predictions"][label]["error_ev"]) for x in sub]),
                    molecule_weighted_mae_ev=mean([mean([abs(x["predictions"][label]["error_ev"]) for x in sub if x["system"]==m]) for m in molecules]),
                    original_mae_ev=mean([abs(x["original_error_ev"]) for x in sub]),
                    constant_09_mae_ev=mean([abs(x["constant_09_error_ev"]) for x in sub]),
                    guard_failures=[dict(case=x["case"],target=x["target"],original_error_ev=x["original_error_ev"],
                        model_error_ev=x["predictions"][label]["error_ev"]) for x in sub if abs(x["original_error_ev"])<=.15
                        and abs(x["predictions"][label]["error_ev"])-abs(x["original_error_ev"])>.1000001])
            entry[part]=dict(**metric(sample),by_family={f:metric([x for x in sample if x["family"]==f]) for f in ("npi","ppi","rydberg","ct")},
                by_method={m:metric([x for x in sample if x["method"]==m]) for m in ("B3LYP","PBE0")})
        metrics[label]=entry
    report=dict(frozen_pairs=frozen,metrics=metrics,rows=rows,max_residual_hartree=max(residuals,default=None),
        minimum_gamma_k_eigenvalue_hartree=min(mineig,default=None),negative_root_cases=negative,
        note="All parameters were selected from training before joint-study external solves. Parameter grid is exploratory, not a global continuous optimum. External set has been reused in earlier experiments.")
    (OUT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    if "--plot" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        peromega={}
        for item in frozen["selected_training_scores"]:
            peromega.setdefault(item["omega"],item["label"])
        data=[metrics[peromega[w]] for w in sorted(peromega)]
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        axes[0].plot([x["omega"] for x in data],[x["scale"] for x in data],"o-",color="#2458a5")
        axes[0].axhline(.9,color="gray",ls=":",label="fixed 0.9 control")
        axes[0].set_xlabel(r"$\omega$ / bohr$^{-1}$");axes[0].set_ylabel(r"Short-range scale $\lambda$")
        axes[0].set_title("Training-selected compensation");axes[0].legend(frameon=False)
        for part,color,marker in (("training","#2458a5","o"),("holdout","#c55a11","s")):
            axes[1].plot([x["omega"] for x in data],[x[part]["mae_ev"] for x in data],color=color,marker=marker,label=part)
            axes[1].axhline(data[0][part]["constant_09_mae_ev"],color=color,ls=":",lw=1)
        axes[1].set_xlabel(r"$\omega$ / bohr$^{-1}$");axes[1].set_ylabel("QUEST TBE MAE / eV")
        axes[1].set_title("Best sampled training profile at each range")
        axes[1].legend(frameon=False)
        for ax in axes:ax.grid(alpha=.2)
        fig.savefig(OUT/"joint_range_sensitivity.png",dpi=180);fig.savefig(OUT/"joint_range_sensitivity.pdf")
        plt.close(fig)
    print(json.dumps(dict(metrics={k:{f:v for f,v in e.items() if f not in ("training","holdout")}|
        {p:{f:v for f,v in e[p].items() if f not in ("by_family","by_method","guard_failures")}|
            {"guards":len(e[p]["guard_failures"])} for p in ("training","holdout")} for k,e in metrics.items()},
        max_residual_hartree=report["max_residual_hartree"]),indent=2))


if __name__=="__main__":main()
