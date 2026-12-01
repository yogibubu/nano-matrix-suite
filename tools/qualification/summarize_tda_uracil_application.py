#!/usr/bin/env python3
"""Common-state uracil comparison, virtual/intensity convergence and basis audit."""
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"docs/reports/tda_uracil_application_20261022"
mean=lambda x:statistics.mean(x) if x else None


def reliable(trial,root):
    return next((m for m in trial["matched_to_selected"] if m["reference_root"]==root and m["reliable"]),None)


def cross_basis():
    import platform
    if not platform.node().startswith("oracle"):raise SystemExit("Evaluate cross-basis AO integrals on Oracle")
    import qualify_tda_jk_references as r
    q,np=r.q,r.np
    q.lib.num_threads(8)
    folders=[OUT/"results"/s for s in ("pbe0_avdz","pbe0_avtz")]
    refs=[q.ImportedTDAReference.from_npz(p/"reference.npz") for p in folders]
    mols=[q.gto.M(atom=[(int(z),xyz) for z,xyz in zip(ref.atomic_numbers,ref.coordinates_bohr)],basis=b,
        cart=True,unit="Bohr",verbose=0) for ref,b in zip(refs,("aug-cc-pVDZ","aug-cc-pVTZ"))]
    overlap=q.gto.intor_cross("int1e_ovlp",*mols)
    no=int(sum(refs[0].occupations>1));c1,c2=[ref.coefficients for ref in refs]
    oo=c1[:,:no].T@overlap@c2[:,:no];vv=c1[:,no:].T@overlap@c2[:,no:]
    spectra=[np.load(p/"selected_full.npz") for p in folders]
    projected=np.array([oo@x.reshape(no,-1)@vv.T for x in spectra[1]["amplitudes"]]).reshape(len(spectra[1]["amplitudes"]),-1)
    matches=q.assignment(spectra[0]["amplitudes"],projected,spectra[0]["energies_hartree"]*q.EV,spectra[1]["energies_hartree"]*q.EV)
    payload=dict(matches=matches,measure="Unnormalized transition-density overlap using cross-basis AO overlap; not a many-electron determinant overlap",left="pbe0_avdz",right="pbe0_avtz")
    (OUT/"basis_overlap.json").write_text(json.dumps(payload,indent=2)+"\n")


def main():
    if "--basis-overlap" in sys.argv:cross_basis()
    protocol=json.loads((OUT/"protocol.json").read_text());rows=[];cases={};window_details=[];residual=[]
    for path in sorted((OUT/"results").glob("*/result.json")):
        data=json.loads(path.read_text());name=data["case"]
        for spectrum in [data["selected"],data["original"],*data["windows"]]:residual.extend(spectrum["residuals_hartree"])
        for target in data["assignments"]:
            row=dict(case=name,method=data["method"],basis=data["basis"],target=target["metadata_index"],family=target["family"],state=target["state"],
                tbe_ev=target["tbe_ev"],reference_strength=target["reference_strength"],resolved=target["resolved"],selected_root=target["reference_root"],predictions={})
            if target["resolved"]:
                root=target["reference_root"];energy=data["selected"]["roots_ev"][root-1];strength=data["selected"]["oscillator_strengths"][root-1]
                row["predictions"]["selected"]=dict(energy_ev=energy,error_ev=energy-target["tbe_ev"],strength=strength)
                for label,trial in [("original",data["original"]),*[(f"std2_{s['cutoff_ev']}",s) for s in data["std2"]]]:
                    match=reliable(trial,root)
                    if match:
                        k=match["root"]-1;e=trial["roots_ev"][k]
                        f=trial["oscillator_strengths"][k] if label=="original" else trial["printed_oscillator_strengths"][k]
                        row["predictions"][label]=dict(energy_ev=e,error_ev=e-target["tbe_ev"],strength=f,match=match)
                        if label.startswith("std2"):row["predictions"][label]["common_ao_strength"]=trial["common_ao_oscillator_strengths"][k]
                for trial in data["windows"]:
                    match=reliable(trial,root);item=dict(case=name,target=target["metadata_index"],window_ev=trial["window_ev"],nvirtual=trial["nvirtual"],resolved=match is not None,accepted=False)
                    if match:
                        k=match["root"]-1;de=trial["roots_ev"][k]-energy;df=trial["oscillator_strengths"][k]-strength
                        tol=protocol["convergence"];item.update(energy_change_ev=de,strength_change=df,overlap=match["overlap"],margin=match["two_sided_margin"])
                        item["accepted"]=abs(de)<=tol["energy_ev"] and abs(df)<=tol["strength_absolute"]+tol["strength_relative"]*max(abs(strength),abs(trial["oscillator_strengths"][k])) and match["overlap"]>=tol["overlap"] and match["two_sided_margin"]>=tol["margin"]
                    window_details.append(item)
            rows.append(row)
        sample=[row for row in rows if row["case"]==name and all(x in row["predictions"] for x in ("selected","original","std2_20"))]
        window_summary=[]
        for window in protocol["windows_ev"]:
            items=[x for x in window_details if x["case"]==name and x["window_ev"]==window]
            window_summary.append(dict(window_ev=window,targets=len(items),accepted=bool(items) and all(x["accepted"] for x in items),
                max_energy_change_ev=max((abs(x["energy_change_ev"]) for x in items if x["resolved"]),default=None),
                max_strength_change=max((abs(x["strength_change"]) for x in items if x["resolved"]),default=None),
                nvirtual=items[0]["nvirtual"] if items else None))
        accepted_window=next((w["window_ev"] for i,w in enumerate(window_summary) if all(x["accepted"] for x in window_summary[i:])),None)
        cases[name]=dict(method=data["method"],basis=data["basis"],assigned=sum(t["resolved"] for t in data["assignments"]),expected=len(data["assignments"]),
            common_states=len(sample),secondary_quest_mae_ev={k:mean([abs(row["predictions"][k]["error_ev"]) for row in sample]) for k in ("original","selected","std2_20")},
            windows=window_summary,accepted_reduced_window_ev=accepted_window,full_virtual_count=data["selected"]["nvirtual"],
            secondary_lr_ccsd_strength_mae={k:mean([abs(row["predictions"][k]["strength"]-row["reference_strength"]) for row in sample if row["predictions"][k]["strength"] is not None and row["reference_strength"] is not None]) for k in ("selected","std2_20")})
    basis=[]
    if (OUT/"basis_overlap.json").exists():
        audit=json.loads((OUT/"basis_overlap.json").read_text())
        for row in rows:
            if row["case"]!="pbe0_avdz" or not row["resolved"]:continue
            match=next((m for m in audit["matches"] if m["root"]==row["selected_root"] and m["reliable"]),None)
            other=next((y for y in rows if y["case"]=="pbe0_avtz" and y["target"]==row["target"] and y["resolved"]),None)
            if other and match and match["reference_root"]==other["selected_root"]:
                basis.append(dict(target=row["target"],transition_density_overlap=match["overlap"],margin=match["two_sided_margin"],
                    energy_change_ev=other["predictions"]["selected"]["energy_ev"]-row["predictions"]["selected"]["energy_ev"],
                    strength_change=other["predictions"]["selected"]["strength"]-row["predictions"]["selected"]["strength"]))
            else:basis.append(dict(target=row["target"],resolved=False))
    experiment=None;experimental_comparison={};curves={}
    if (OUT/"experimental_reference.json").exists():
        import numpy as np
        experiment=json.loads((OUT/"experimental_reference.json").read_text());grid=np.linspace(3.1,6.2,6201)
        sigma=experiment["analysis"]["broadening_sigma_ev"];band=(grid>=4.6)&(grid<=5.7)
        for name in cases:
            raw=json.loads((OUT/"results"/name/"result.json").read_text());std=next(s for s in raw["std2"] if s["cutoff_ev"]==20)
            experimental_comparison[name]={};curves[name]={}
            for label,energies,strengths in (("original",raw["original"]["roots_ev"],raw["original"]["oscillator_strengths"]),
                ("selected",raw["selected"]["roots_ev"],raw["selected"]["oscillator_strengths"]),
                ("std2",std["roots_ev"],std["common_ao_oscillator_strengths"])):
                y=np.exp(-.5*((grid[:,None]-np.array(energies)[None,:])/sigma)**2)@np.array(strengths)
                peak=float(grid[band][np.argmax(y[band])]);curves[name][label]=(grid,y/max(y[band]))
                experimental_comparison[name][label]=dict(unshifted_broadened_peak_ev=peak,
                    unshifted_broadened_peak_nm=1239.8419843320026/peak,
                    displacement_from_measured_band_maximum_ev=peak-experiment["peak_energy_ev"],
                    caveat="Band-maximum displacement for a display-broadened vertical spectrum, not a vertical state error or a vibronic validation")
    report=dict(protocol=protocol,cases=cases,rows=rows,window_details=window_details,basis_checks=basis,max_residual_hartree=max(residual,default=None),
        primary_experimental_reference=experiment,experimental_band_comparison=experimental_comparison,
        note="Separate observables: QUEST correlated electronic vertical energies and measured gas-phase band maximum. Fixed lambda=.9; no refit. Display broadening is not a vibronic model; LR-CCSD strengths are theoretical.")
    (OUT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    if "--plot" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,len(cases),figsize=(4.2*len(cases),3.8),squeeze=False,layout="constrained")
        for ax,(name,case) in zip(axes[0],cases.items()):
            raw=json.loads((OUT/"results"/name/"result.json").read_text())
            std=next(s for s in raw["std2"] if s["cutoff_ev"]==20)
            for label,energies,strengths,color,offset in (
                ("selected",raw["selected"]["roots_ev"],raw["selected"]["oscillator_strengths"],"#2458a5",-.012),
                ("std2 (20 eV)",std["roots_ev"],std["printed_oscillator_strengths"],"#c55a11",.012)):
                first=True
                for energy,strength in zip(energies,strengths):
                    if strength is not None and 4.2<=energy<=7.4:
                        ax.vlines(energy+offset,0,strength,colors=color,lw=2,label=label if first else None);first=False
            for i,t in enumerate(protocol["targets"]):ax.vlines(t["tbe_ev"],0,t["reference_strength"],color="black",ls="--",label="QUEST / LR-CCSD f" if i==0 else None)
            ax.set(title=name.replace("_"," / "),xlabel="Vertical energy / eV",ylabel="Oscillator strength",xlim=(4.2,7.4));ax.grid(alpha=.2)
            ax.legend(frameon=False,fontsize=8)
        fig.suptitle("Secondary theoretical control: QUEST TBE and LR-CCSD strengths")
        fig.savefig(OUT/"uracil_stick_comparison.png",dpi=180);fig.savefig(OUT/"uracil_stick_comparison.pdf");plt.close(fig)
        if experiment:
            fig,axes=plt.subplots(1,len(cases),figsize=(4.2*len(cases),3.8),squeeze=False,layout="constrained")
            for ax,name in zip(axes[0],cases):
                for label,color in (("original","#777777"),("selected","#2458a5"),("std2","#c55a11")):
                    grid,y=curves[name][label];ax.plot(grid,y,color=color,label=label,lw=1.5)
                ax.axvline(experiment["peak_energy_ev"],color="black",ls="--",label="measured band max. (~245 nm)")
                ax.set(title=name.replace("_"," / "),xlabel="Photon energy / eV",ylabel="Normalized display spectrum",xlim=(3.1,6.2))
                ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=7)
            fig.suptitle("Unshifted vertical spectra; Gaussian sigma=0.10 eV (no vibronic model)")
            fig.savefig(OUT/"uracil_experimental_comparison.png",dpi=180);fig.savefig(OUT/"uracil_experimental_comparison.pdf");plt.close(fig)
    print(json.dumps(dict(cases=cases,basis_checks=basis,max_residual_hartree=report["max_residual_hartree"]),indent=2))


if __name__=="__main__":main()
