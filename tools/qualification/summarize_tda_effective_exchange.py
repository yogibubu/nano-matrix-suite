#!/usr/bin/env python3
"""Summarize actual rediagonalizations on common reliably matched states."""
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"docs/reports/tda_effective_exchange_20261022"
mean=lambda x:statistics.mean(x) if x else None


def main():
    protocol=json.loads((OUT/"protocol.json").read_text());rows=[];residuals=[];negative=[]
    for path in sorted((OUT/"cases").glob("*/result.json")):
        data=json.loads(path.read_text())
        for trial in data["trials"]:
            if trial["max_residual_hartree"] is not None:residuals.append(trial["max_residual_hartree"])
            if trial["negative_root_count"]:negative.append(dict(case=data["case"],scale=trial["scale"],count=trial["negative_root_count"]))
        for t,slope in zip(data["targets"],data["baseline_slopes_ev_per_lambda"]):
            row=dict(case=data["case"],partition=data["partition"],
                method="PBE0" if data["case"].endswith("pbe0") else "B3LYP",system=data["case"].rsplit("_",1)[0],
                target=t["metadata_index"],family=t["family"],state=t["state"],
                tbe_ev=t["tbe_ev"],baseline_error_ev=t["baseline_error_ev"],
                derivative_ev_per_lambda=slope,predictions={})
            for trial in data["trials"]:
                x=next(x for x in trial["targets"] if x["metadata_index"]==t["metadata_index"])
                if x["resolved"]:
                    row["predictions"][str(trial["scale"])]=dict(energy_ev=x["energy_ev"],error_ev=x["error_ev"],
                        change_ev=x["error_ev"]-t["baseline_error_ev"],overlap=x["match"]["overlap"],
                        root=x["match"]["root"],ax_response=trial["ax_response"])
            rows.append(row)
    metrics={}
    for part in ("training","holdout"):
        allrows=[x for x in rows if x["partition"]==part];table=[]
        for scale in protocol["scales"]:
            label=str(scale);sample=[x for x in allrows if label in x["predictions"]]
            def metric(sub):
                guards=[x for x in sub if abs(x["baseline_error_ev"])<=.15]
                return dict(n=len(sub),mae_ev=mean([abs(x["predictions"][label]["error_ev"]) for x in sub]),
                    baseline_mae_ev=mean([abs(x["baseline_error_ev"]) for x in sub]),
                    mean_shift_ev=mean([x["predictions"][label]["change_ev"] for x in sub]),
                    max_absolute_shift_ev=max((abs(x["predictions"][label]["change_ev"]) for x in sub),default=None),
                    accurate_state_guard_violations=[dict(case=x["case"],target=x["target"],
                        baseline_error_ev=x["baseline_error_ev"],model_error_ev=x["predictions"][label]["error_ev"])
                        for x in guards if abs(x["predictions"][label]["error_ev"])-abs(x["baseline_error_ev"])>.1000001])
            record=dict(scale=scale,**metric(sample),
                by_method={m:metric([x for x in sample if x["method"]==m]) for m in ("B3LYP","PBE0")},
                by_family={f:metric([x for x in sample if x["family"]==f]) for f in ("npi","ppi","rydberg","ct")})
            table.append(record)
        metrics[part]=table
    frozen_candidates={}
    for key in ("training_molecule_weighted_linearized_mse_optimum","training_guarded_linearized_optimum"):
        scale=round(protocol[key],8);label=str(scale)
        eligible=[x for x in rows if x["partition"]=="holdout" and label in x["predictions"]]
        delta_by_molecule={m:mean([abs(x["predictions"][label]["error_ev"])-abs(x["baseline_error_ev"])
            for x in eligible if x["system"]==m]) for m in sorted({x["system"] for x in eligible})}
        frozen_candidates[key]=dict(scale=scale,holdout_molecule_mae_changes_ev=delta_by_molecule)
    report=dict(protocol=protocol,metrics=metrics,rows=rows,candidates=frozen_candidates,
        maximum_residual_hartree=max(residuals,default=None),negative_root_cases=negative,
        note="Baseline errors in each comparison use exactly the same resolved states. State identities are followed by amplitude overlap; no energy-nearest TBE selection. No refit to holdout.")
    (OUT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    if "--plot" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for part,color,marker in (("training","#2458a5","o"),("holdout","#c55a11","s")):
            data=metrics[part];x=[t["scale"] for t in data];y=[t["mae_ev"] for t in data]
            n=next(t["n"] for t in data if t["scale"]==1.)
            for ax in axes:
                ax.plot(x,y,color=color,marker=marker,label=f"{part} (n={n})",markersize=4)
                ax.axhline(next(t["mae_ev"] for t in data if t["scale"]==1.),color=color,ls=":",lw=1)
                ax.set_xlabel(r"$\lambda=a_X^{response}/a_X^{ground}$")
                ax.set_ylabel("QUEST TBE MAE / eV");ax.grid(alpha=.2)
        axes[0].set_title("Exchange sensitivity; original Ohno J and K")
        axes[1].set_title("Detail near the original response")
        axes[1].set_xlim(.72,1.28);axes[1].set_ylim(.4,.95)
        axes[0].legend(frameon=False);axes[1].axvline(1.,color="gray",ls="--",lw=1)
        fig.savefig(OUT/"exchange_sensitivity.png",dpi=180)
        fig.savefig(OUT/"exchange_sensitivity.pdf")
        plt.close(fig)
    print(json.dumps(dict(metrics={p:[{k:v for k,v in x.items() if k not in ('by_method','by_family')} for x in t]
        for p,t in metrics.items()},maximum_residual_hartree=report["maximum_residual_hartree"]),indent=2))


if __name__=="__main__":main()
