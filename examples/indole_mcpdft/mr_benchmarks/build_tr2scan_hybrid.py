"""Recombine the completed translated-r2SCAN energies with 25% CAS XC.

Equal exchange and correlation mixing gives 0.25 E_CAS + 0.75 E_PDFT.
No electronic calculation, active-space selection or optimization is run.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

EV = 27.211386245988


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("references", type=Path)
    a = p.parse_args()
    results = {}
    for name in ("indole", "pyridine"):
        pure = json.loads((a.root / name / "result.json").read_text())
        source = a.references / name / "wavefunction.npz"
        assert pure["status"] == "PASS"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == pure["source_hashes"]["wavefunction.npz"]
        archive = json.loads((a.references / name / "result.json").read_text())
        order = archive["physical_root_order"]
        cas = np.load(source)["energies"][order]
        models = dict(pure["comparisons"])
        for label, parent in (("tr2SCAN_25", "tr2SCAN"), ("tPBE0", "tPBE")):
            parent_energy = np.array(models[parent]["energies_hartree"])
            energies = .25 * cas + .75 * parent_energy
            excitation = (energies[1:] - energies[0]) * EV
            models[label] = dict(energies_hartree=energies.tolist(),
                                 excitation_ev=excitation.tolist(),
                                 signed_separation_ev=float(excitation[1] - excitation[0]))
        np.testing.assert_allclose(models["tPBE0"]["excitation_ev"],
                                   archive["tPBE0_excitation_ev"], atol=1e-8, rtol=0)
        results[name] = dict(labels=pure["labels"], request=pure["request"],
                             source_hashes=pure["source_hashes"],
                             casscf_energies_hartree=cas.tolist(), models=models)
    result = dict(status="PASS", hybrid_exchange=0.25, hybrid_correlation=0.25,
                  formula="E_hybrid = 0.25 E_CASSCF + 0.75 E_translated_r2SCAN",
                  new_electronic_calculations=False, systems=results)
    (a.root / "hybrid25_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Matched-reference translated-r2SCAN comparison", "",
             "Vertical excitations in eV; PCS2 geometries, jun-cc-pVTZ, "
             "equal-weight three-state references. Grid level 4. No reference reoptimization.", "",
             "| Molecule | Model | First state | Second state | Signed separation |",
             "|---|---|---:|---:|---:|"]
    for name, system in results.items():
        for label in ("tPBE", "tPBE0", "tr2SCAN", "tr2SCAN_25", "ours"):
            m = system["models"][label]
            x, y = m["excitation_ev"]
            lines.append(f"| {name} | {label} | {x:.6f} | {y:.6f} | {m['signed_separation_ev']:+.6f} |")
    lines += ["", "Indole: Lb, La; separation La−Lb. Pyridine: nπ*, ππ*; separation ππ*−nπ*.",
              "", "The research PBE model uses the archived rational law and no additional sigma-response correction.",
              "The two 25% hybrids mix the full CAS exchange-correlation contribution with 75% of their parent on-top functional."]
    (a.root / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
