#!/usr/bin/env python3
"""Compare 100% exchange tails with the lambda=.9 constant response."""
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"docs/reports/tda_long_range_exchange_20261022"
if "--tail-only" in sys.argv:OUT=ROOT/"docs/reports/tda_exchange_tail_control_20261022"
mean=lambda x:statistics.mean(x) if x else None


def main():
    protocol=json.loads((OUT/"protocol.json").read_text());rows=[];residual=[];identities=[];negative=[];mineig=[]
    for p in sorted((OUT/"cases").glob("*/result.json")):
        data=json.loads(p.read_text())
        for trial in data["trials"]:
            residual.append(trial["max_residual_hartree"])
            mineig.append(trial["effective_exchange_min_eigenvalue_hartree"])
            if trial["constant_identity_max_error_hartree"] is not None:identities.append(trial["constant_identity_max_error_hartree"])
            if trial["negative_root_count"]:negative.append(dict(case=data["case"],omega=trial["omega_bohr_inverse"],count=trial["negative_root_count"]))
        for target in data["targets"]:
            row=dict(case=data["case"],partition=data["partition"],system=data["case"].rsplit("_",1)[0],
                method="PBE0" if data["case"].endswith("pbe0") else "B3LYP",target=target["metadata_index"],
                family=target["family"],state=target["state"],tbe_ev=target["tbe_ev"],baseline_error_ev=target["baseline_error_ev"],predictions={})
            for trial in data["trials"]:
                x=next(x for x in trial["targets"] if x["metadata_index"]==target["metadata_index"])
                if x["resolved"]:row["predictions"][str(trial["omega_bohr_inverse"])]=x
            rows.append(row)
    tables={}
    for part in ("training","holdout"):
        table=[];allrows=[x for x in rows if x["partition"]==part]
        for omega in protocol["omegas_bohr_inverse"]:
            label=str(omega);sample=[x for x in allrows if label in x["predictions"] and "0.0" in x["predictions"]]
            def metric(sub):
                return dict(n=len(sub),mae_ev=mean([abs(x["predictions"][label]["error_ev"]) for x in sub]),
                    constant_09_mae_ev=mean([abs(x["predictions"]["0.0"]["error_ev"]) for x in sub]),
                    original_mae_ev=mean([abs(x["baseline_error_ev"]) for x in sub]),
                    mean_shift_from_constant_09_ev=mean([x["predictions"][label]["energy_ev"]-x["predictions"]["0.0"]["energy_ev"] for x in sub]),
                    guards=[dict(case=x["case"],target=x["target"],baseline_error_ev=x["baseline_error_ev"],
                        model_error_ev=x["predictions"][label]["error_ev"])
                        for x in sub if abs(x["baseline_error_ev"])<=.15 and abs(x["predictions"][label]["error_ev"])-abs(x["baseline_error_ev"])>.1000001])
            table.append(dict(omega=omega,**metric(sample),
                by_method={m:metric([x for x in sample if x["method"]==m]) for m in ("B3LYP","PBE0")},
                by_family={f:metric([x for x in sample if x["family"]==f]) for f in ("npi","ppi","rydberg","ct")}))
        tables[part]=table
    report=dict(protocol=protocol,metrics=tables,rows=rows,max_residual_hartree=max(residual,default=None),
        omega_zero_constant_identity_max_error_hartree=max(identities,default=None),
        minimum_effective_exchange_eigenvalue_hartree=min(mineig,default=None),negative_root_cases=negative,
        note="Every comparison uses only common reliable state identities at omega and at constant lambda=.9; original errors use that same sample. No external fit.")
    (OUT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    if "--plot" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for part,color,marker in (("training","#2458a5","o"),("holdout","#c55a11","s")):
            data=tables[part];x=[t["omega"] for t in data];y=[t["mae_ev"] for t in data]
            for ax in axes:
                ax.plot(x,y,color=color,marker=marker,label=part,markersize=4)
                ax.axhline(data[0]["mae_ev"],color=color,ls=":",lw=1)
                ax.set_xlabel(r"$\omega$ / bohr$^{-1}$");ax.set_ylabel("QUEST TBE MAE / eV");ax.grid(alpha=.2)
        axes[0].set_title("Onsite-preserving tail control" if "--tail-only" in sys.argv else r"$a_{SR}=0.9 a_{GS}$; $a_{LR}=1$")
        axes[1].set_title("Slow onset of full long-range exchange");axes[1].set_xlim(-.0005,.021)
        axes[0].legend(frameon=False)
        fig.savefig(OUT/"long_range_sensitivity.png",dpi=180);fig.savefig(OUT/"long_range_sensitivity.pdf")
        plt.close(fig)
    print(json.dumps(dict(metrics={p:[{k:v for k,v in x.items() if k not in ("by_method","by_family","guards")} for x in t]
        for p,t in tables.items()},max_residual=report["max_residual_hartree"],identity=report["omega_zero_constant_identity_max_error_hartree"]),indent=2))


if __name__=="__main__":main()
