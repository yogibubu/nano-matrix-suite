"""Format the completed, unpublished hybrid/MC25 comparison; no calculations."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--mc25-sensitivity", type=Path, help="completed 20%/36% comparison result")
    p.add_argument("--cms-mc25-fraction", type=Path, help="additional completed CMS/MC25 fraction result")
    a = p.parse_args()
    root = a.report
    result = json.loads((root / "mc25/result.json").read_text())
    mc = result["control"]
    lp = json.loads((root / "lpdft40/result.json").read_text())["rows"][0]
    cms = json.loads((root / "pair_l35_c15/cms15/result.json").read_text())["rows"][0]
    rows = [dict(method="MC-PDFT", functional="tPBE hybrid", **{k: mc[k] for k in ("fraction", "Lb_ev", "La_ev", "La_minus_Lb_ev")}),
            dict(method="L-PDFT", functional="tPBE hybrid", **{k: lp[k] for k in ("fraction", "Lb_ev", "La_ev", "La_minus_Lb_ev")}),
            dict(method="CMS-PDFT", functional="tPBE hybrid", **{k: cms[k] for k in ("fraction", "Lb_ev", "La_ev", "La_minus_Lb_ev")})]
    for name in ["MC-PDFT", "L-PDFT", "CMS-PDFT"]:
        item = result["methods"][name]
        if not item["character_assignment_qualified"]:
            raise ValueError(f"state assignment is not qualified for {name}/MC25")
        rows.append(dict(method=name, functional="MC25", **{k: item[k] for k in ("fraction", "Lb_ev", "La_ev", "La_minus_Lb_ev")}))
    sensitivity = None
    if a.mc25_sensitivity is not None:
        sensitivity = json.loads(a.mc25_sensitivity.read_text())
        for point in sensitivity["points"]:
            for name in ["MC-PDFT", "L-PDFT", "CMS-PDFT"]:
                item = point["methods"][name]
                if not item["character_assignment_qualified"]:
                    raise ValueError(f"state assignment is not qualified for {name} at {point['fraction']}")
                rows.append(dict(method=name, functional="MC25*", **{k: item[k] for k in ("fraction", "Lb_ev", "La_ev", "La_minus_Lb_ev")}))
        if a.cms_mc25_fraction is not None:
            item = json.loads(a.cms_mc25_fraction.read_text())
            if not item["character_assignment_qualified"]:
                raise ValueError("additional CMS assignment is not qualified")
            rows.append(dict(method="CMS-PDFT", functional="MC25*", **{k: item[k] for k in ("fraction", "Lb_ev", "La_ev", "La_minus_Lb_ev")}))
        order = {"MC-PDFT": 0, "L-PDFT": 1, "CMS-PDFT": 2}
        rows[3:] = sorted(rows[3:], key=lambda x: (order[x["method"]], x["fraction"]))
    rows.append(dict(method="DFT/MRCI", functional="literature", fraction=None,
                     Lb_ev=4.6135, La_ev=4.9816, La_minus_Lb_ev=.3681))
    out = root / "hybrid_mc25_comparison"
    out.mkdir(exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(rows, indent=2)+"\n")
    with (out / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    table = ["| Method | On-top functional | CASSCF fraction | Lb / eV | La / eV | La - Lb / eV |",
             "|---|---|---:|---:|---:|---:|"]
    texrows = []
    for row in rows:
        fraction = "---" if row["fraction"] is None else f"{100*row['fraction']:.0f}%"
        table.append(f"| {row['method']} | {row['functional']} | {fraction} | {row['Lb_ev']:.4f} | {row['La_ev']:.4f} | {row['La_minus_Lb_ev']:+.4f} |")
        tfraction = "---" if row["fraction"] is None else f"{100*row['fraction']:.0f}\\%"
        texrows.append(f"{row['method']} & {row['functional']} & {tfraction} & {row['Lb_ev']:.4f} & {row['La_ev']:.4f} & {row['La_minus_Lb_ev']:+.4f} \\\\")
    notes = ["Unchanged published geometry; aug-cc-pVDZ; common CAS(10,9) with equal S0/Lb/La weights. MC25 uses its published parameters, including the 28% CASSCF fraction. No experimental shifts or parameter refitting.",
             "MC-PDFT/tPBE at 30% and L-PDFT/tPBE at 40% differ by 0.0020 eV for Lb and 0.0073 eV for La. Similar energies at this geometry do not imply identical state mixing or potential surfaces. MC-PDFT, CMS-PDFT and L-PDFT are distinct formulations.",
             "The fraction is the multiconfigurational energy mixing parameter, not simply a Kohn-Sham HF-exchange percentage. L-PDFT hybridizes its full effective Hamiltonian; CMS retains its off-diagonal molecular-Hamiltonian elements.",
             "Working choice: standard MC-PDFT/MC25, with its published 28% fraction and all other parameters unchanged, is the electronic-energy reference. This avoids molecule-specific tuning. The tPBE comparisons demonstrate that different hybrid fractions can bring MC-PDFT and L-PDFT energies close together; a corresponding MC25 fraction scan has not been performed. Changing its 28% would define a modified MC25 model.",
             "DFT/MRCI literature: Brand et al., DOI 10.1039/C001776K. Its CC2/cc-pVTZ geometries differ from the geometry of the present calculations; this is not a matched-geometry method error. These are theoretical vertical energies, not experimental 0-0 origins.",
             "MC25: Zhang et al., JCTC 2025, 21, 10945-10960, DOI 10.1021/acs.jctc.5c01321. Functional comparison at one geometry; basis, active-space and quadrature convergence remain to be established.",
             "Unpublished research note. These results remain outside the Chemistry - A European Journal Perspective."]
    if sensitivity is not None:
        notes[0] = "Unchanged published geometry; aug-cc-pVDZ; common CAS(10,9) with equal S0/Lb/La weights. MC25 denotes the standard 28% model. MC25* changes only the hybrid fraction, with all other fitted parameters unchanged. No empirical shifts."
        notes[3] = "Working choice: standard MC-PDFT/MC25 at 28% remains the electronic-energy reference without indole-specific tuning. The user-selected fractions explicitly test sensitivity in the three formulations."
        lp36 = next(x for x in sensitivity["points"] if x["fraction"] == .36)["methods"]["L-PDFT"]
        mc28 = result["methods"]["MC-PDFT"]
        notes.insert(4, f"MC-PDFT/MC25 at 28% versus L-PDFT/MC25* at 36%: absolute differences are {abs(lp36['Lb_ev']-mc28['Lb_ev']):.4f} eV for Lb, {abs(lp36['La_ev']-mc28['La_ev']):.4f} eV for La and {abs(lp36['La_minus_Lb_ev']-mc28['La_minus_Lb_ev']):.4f} eV for the separation. This is a fixed-reference comparison at one geometry.")
    (out / "comparison.md").write_text("# Indole: hybrid fractions and MC25\n\n"+"\n".join(table)+"\n\n"+"\n\n".join(notes)+"\n")
    tex = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=18mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,booktabs,hyperref}
\hypersetup{colorlinks=true,urlcolor=blue}
\setlength{\parindent}{0pt}
\setlength{\parskip}{7pt}
\begin{document}
\begin{center}\Large\bfseries Indole: hybrid fractions and MC25\end{center}
\begin{center}Research note --- 23 December 2026\end{center}
\begin{center}
\begin{tabular}{llrrrr}\toprule
Method & On-top functional & Fraction & $L_{\mathrm b}$/eV & $L_{\mathrm a}$/eV & $\Delta_{\mathrm{ab}}$/eV\\\midrule
""" + "\n".join(texrows[:3]) + "\n\\midrule\n" + "\n".join(texrows[3:-1]) + "\n\\midrule\n" + texrows[-1] + r"""
\bottomrule\end{tabular}\end{center}
"""
    def escape(s):
        return s.replace("%", r"\%").replace("_", r"\_")
    tex += "\n\n".join(escape(n) for n in notes)+"\n\\end{document}\n"
    (out / "comparison.tex").write_text(tex)
    print("\n".join(table))


if __name__ == "__main__":
    main()
