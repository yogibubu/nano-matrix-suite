#!/usr/bin/env python3
"""Apply frozen qualification gates without refitting the external sample."""
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/reports/tda_jk_finalization_20261022"


def read(p): return json.loads(p.read_text())
def mean(x): return statistics.mean(x) if x else None
def matched(trial, root):
    return next((m for m in trial["matched_to_baseline"]
                 if m["reference_root"] == root and m["reliable"]), None)


def main():
    protocol = read(OUT/"protocol.json")
    audit = read(OUT/"reference_audit.json")
    rows, unresolved, numerical, basis_rows = [], [], [], []
    for path in sorted((OUT/"evaluation").glob("*/result.json")):
        data = read(path); name = data["case"]; training = data["partition"] == "training"
        base = None if training else read(OUT/"holdout"/name/"result.json")
        for trial in data["trials"]:
            numerical.append(dict(case=name, label=trial["label"],
                max_residual_hartree=trial["max_residual_hartree"],
                gamma_j_min_eigenvalue=trial["gamma_j_min_eigenvalue"]))
        for item in data["assignments"]:
            target = item["target"] if training else item
            if not target["resolved"]:
                unresolved.append(dict(case=name, target=target["metadata_index"], reason="assignment")); continue
            root = item["baseline_root"] if training else target["reference_root"]
            baseline_error = item["baseline_error_ev"] if training else base["roots_ev"][root-1]-target["tbe_ev"]
            row = dict(case=name, partition=data["partition"], method="PBE0" if "pbe0" in name else "B3LYP",
                system=name.split("_b3lyp")[0].split("_pbe0")[0],
                target=target["metadata_index"], family=target["family"], state=target["state"],
                tbe_ev=target["tbe_ev"], baseline_error_ev=baseline_error, baseline_root=root, predictions={})
            for trial in data["trials"]:
                m = matched(trial, root)
                if m:
                    energy = trial["roots_ev"][m["root"]-1]
                    row["predictions"][trial["label"]] = dict(energy_ev=energy, error_ev=energy-target["tbe_ev"],
                        root=m["root"], overlap=m["overlap"], margin=m["two_sided_margin"], nvirtual=trial["nvirtual"])
            if base:
                for std in base["std2"]:
                    m = matched(std, root)
                    if m:
                        row["predictions"][f"std2_{std['cutoff_ev']}"] = dict(
                            energy_ev=std["roots_ev"][m["root"]-1],
                            error_ev=std["roots_ev"][m["root"]-1]-target["tbe_ev"],overlap=m["overlap"])
            (basis_rows if name.endswith("_avtz") else rows).append(row)
    # Every model comparison uses the same reliably matched targets.
    metrics = {}
    for partition in ("training", "holdout"):
        sample = [x for x in rows if x["partition"] == partition and
                  all(k in x["predictions"] for k in ("k_only", "separate_jk"))]
        table = {}
        for label in ("baseline", "k_only", "separate_jk", "std2_20"):
            s = [x for x in sample if label == "baseline" or label in x["predictions"]]
            error = lambda x: x["baseline_error_ev"] if label == "baseline" else x["predictions"][label]["error_ev"]
            table[label] = dict(n=len(s), mae_ev=mean([abs(error(x)) for x in s]),
                by_method={m: dict(n=sum(x["method"]==m for x in s),
                    mae_ev=mean([abs(error(x)) for x in s if x["method"]==m])) for m in protocol["methods"]},
                by_family={f: dict(n=sum(x["family"]==f for x in s),
                    mae_ev=mean([abs(error(x)) for x in s if x["family"]==f])) for f in sorted({x["family"] for x in s})})
        if partition == "holdout":
            stdcommon = [x for x in sample if "std2_20" in x["predictions"]]
            table["std2_common_sample"] = {k: dict(n=len(stdcommon),mae_ev=mean([
                abs(x["baseline_error_ev"] if k=="baseline" else x["predictions"][k]["error_ev"]) for x in stdcommon]))
                for k in ("baseline", "k_only", "separate_jk", "std2_20")}
        metrics[partition] = table
    sensitivity = [abs(x["predictions"][k]["energy_ev"]-x["predictions"]["separate_jk"]["energy_ev"])
        for x in rows if x["partition"]=="training" and "separate_jk" in x["predictions"]
        for k in ("a10", "a100") if k in x["predictions"]]
    basis = []
    for x in basis_rows:
        y = next((y for y in rows if y["case"]==x["case"].removesuffix("_avtz") and y["target"]==x["target"]), None)
        if y:
            for k in ("k_only", "separate_jk"):
                if k in x["predictions"] and k in y["predictions"]:
                    basis.append(dict(case=y["case"], target=x["target"], model=k,
                        change_ev=x["predictions"][k]["energy_ev"]-y["predictions"][k]["energy_ev"]))
    windows = []
    for x in rows:
        if x["partition"]!="holdout" or "separate_jk" not in x["predictions"]:continue
        for k in ("window30", "window50", "window100"):
            if k in x["predictions"]:
                delta=x["predictions"][k]["energy_ev"]-x["predictions"]["separate_jk"]["energy_ev"]
                windows.append(dict(case=x["case"],target=x["target"],window=k,change_ev=delta,
                    accepted=abs(delta)<=protocol["criteria"]["virtual_check_maximum_change_ev"]))
    gates = {}
    expected = sum(len(c["targets"]) for c in protocol["holdout"])*len(protocol["methods"])
    c = protocol["criteria"]
    for k in ("k_only", "separate_jk"):
        sample=[x for x in rows if x["partition"]=="holdout" and all(m in x["predictions"] for m in ("k_only","separate_jk"))]
        guards=[dict(case=x["case"],target=x["target"],baseline_error_ev=x["baseline_error_ev"],
            model_error_ev=x["predictions"][k]["error_ev"],
            regression_ev=abs(x["predictions"][k]["error_ev"])-abs(x["baseline_error_ev"]))
            for x in sample if abs(x["baseline_error_ev"])<=c["accurate_state_baseline_cutoff_ev"]]
        basis_k=[x for x in basis if x["model"]==k]
        expected_basis=sum(len(next(z for z in protocol["holdout"] if z["system"]==b["system"])["targets"]) for b in protocol["basis_checks"])
        checks=dict(coverage=len(sample)/expected>=c["minimum_matched_fraction"],
            pooled_mae=metrics["holdout"][k]["mae_ev"]<metrics["holdout"]["baseline"]["mae_ev"],
            method_regression=all(metrics["holdout"][k]["by_method"][m]["mae_ev"]-metrics["holdout"]["baseline"]["by_method"][m]["mae_ev"]<=c["maximum_mae_regression_per_functional_ev"] for m in protocol["methods"]),
            accurate_states=all(g["regression_ev"]<=c["maximum_absolute_regression_on_accurate_state_ev"] for g in guards),
            residuals=all(x["max_residual_hartree"]<=c["maximum_eigen_residual_hartree"] for x in numerical if x["label"]==k),
            basis=len(basis_k)==expected_basis and all(abs(x["change_ev"])<=c["basis_check_maximum_change_ev"] for x in basis_k))
        # Windows are diagnostic. The validated full virtual space is the fallback.
        checks["virtual_space"]=bool(sample) and all(x["predictions"][k]["nvirtual"]==audit["full_virtual_counts"][x["case"]] for x in sample)
        checks["reference_completion"]=all(audit["holdout_reference_complete"].values())
        gates[k]=dict(promoted=all(checks.values()),checks=checks,matched=len(sample),expected=expected,
            accurate_state_guards=guards,virtual_policy="full supplied virtual space; reduced windows only if explicitly validated")
    training=read(OUT/"training_data.json")["rows"]
    std_stability=[abs(x["predictions"]["std2_20"]["energy_ev"]-x["predictions"]["std2_15"]["energy_ev"])
        for x in rows if all(k in x["predictions"] for k in ("std2_15","std2_20"))]
    report=dict(metrics=metrics,gates=gates,rows=rows,unresolved=unresolved,basis_checks=basis,
        virtual_windows=windows,numerical=numerical,
        std2_cutoff_stability=dict(n=len(std_stability),max_change_ev=max(std_stability,default=None)),
        maximum_a_rediagonalization_change_ev=max(sensitivity,default=None),
        coulomb_observability=dict(training_targets=len(training),
            targets_with_monopole_coulomb_below_1e_8_ev=sum(abs(x["monopole_coulomb_ev"])<1e-8 for x in training),
            note="A radial J fit cannot recover Coulomb multipoles when every atomic transition monopole vanishes."))
    (OUT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:report[k] for k in ("metrics","gates","maximum_a_rediagonalization_change_ev","coulomb_observability")},indent=2))


if __name__=="__main__":main()
