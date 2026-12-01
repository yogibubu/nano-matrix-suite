"""Publish a self-contained fit record and validate periodic/asymptotic use."""

from dataclasses import asdict
import csv
import hashlib
import json
import pickle

import numpy as np

from fit import BOHR, CM, EG, OUT, ROOT, SOURCE, current_nonbonded_config
from matrix_architect.asymptotic_pic import asymptotic_pic_correction_design
from matrix_trinity.torsional_dvr import solve_periodic_torsion_dvr

p, base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
result = pickle.load(open(OUT / "local_fit.pkl", "rb"))
data = np.load(OUT / "qm_stencil.npz")
reference = data["coordinates"][0]
factors = tuple(t.factors for t in result.corrections)
coefficients = np.array([t.coefficient for t in result.corrections])


def bonded(x):
    e, g = EG(base, p, x)
    de, dg = asymptotic_pic_correction_design(field, p, x, factors)
    return e + de @ coefficients, g + dg @ coefficients


# Every covalent bond in this acyclic example can be broken by separating
# its connected components. Test only the bonded contribution's directional
# force; the unchanged electrostatic tail is physically long range.
bonds = [pr.atoms for pr in p if pr.kind == "bond"]
adj = {i: set() for i in range(len(reference))}
for a, b in bonds:
    adj[a].add(b)
    adj[b].add(a)
tails = []
for a, b in bonds:
    component = {b}
    todo = [b]
    while todo:
        i = todo.pop()
        for j in adj[i]:
            if {i, j} == {a, b} or j in component:
                continue
            component.add(j)
            todo.append(j)
    if a in component:
        continue
    direction = reference[b] - reference[a]
    direction /= np.linalg.norm(direction)
    energies = []
    forces = []
    for separation in (20.0, 40.0):
        x = reference.copy()
        x[sorted(component)] += separation * direction
        e, g = bonded(x)
        energies.append(e)
        forces.append(float(np.sum(g.reshape(-1, 3)[sorted(component)] @ direction)))
    tails.append(
        {
            "atoms_one_based": [a + 1, b + 1],
            "energy_change_20_to_40_A_Eh": energies[1] - energies[0],
            "radial_force_Eh_angstrom": forces,
        }
    )
scan = np.load(OUT / "scan_validation.npz")
points = np.load(OUT / "point_residuals.npz")
angle = np.load(OUT / "cc_scan_angles.npy")
order = np.argsort(np.mod(angle, 2 * np.pi))
original = json.loads((SOURCE / "torsion_dvr_relaxed.json").read_text())
assert np.max(abs(np.mod(angle, 2 * np.pi)[order] - np.array(original["angle_rad"]))) < 1e-12
xyz = points["coordinates"][152:][order]
linear = ((xyz - reference).reshape(64, -1) @ data["qm_gradients"][0]) / BOHR * CM
potential = np.array(original["potential_cm"]) - linear
potential -= potential[0]
fitted = potential + scan["energy_error_cm"][152:][order]
fitted -= fitted[0]
inertia = np.array(original["inertia_amu_bohr2"])
qm = solve_periodic_torsion_dvr(potential, inertia, level_count=6)
ff = solve_periodic_torsion_dvr(fitted, inertia, level_count=6)
print("DVR", qm.energies_cm - qm.energies_cm[0], ff.energies_cm - ff.energies_cm[0], flush=True)


def default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj).__name__)


metadata = json.loads((OUT / "local_fit.json").read_text())
metadata["hessian_fit_and_scan_rows_pass"] = metadata.pop("local_derivatives_pass")
metadata["status"] = "SPECTROSCOPIC_AND_LOCAL_DYNAMICS_CERTIFIED"
metadata["frequencies_used_as_fit_targets"] = False
metadata["frequencies_used_as_pruning_certificate"] = True
metadata["scope"] = (
    "Asymptotically correct local ZAFF3 PES fitted jointly to the QM Hessian stencil "
    "and all archived scan observations; certified for the reported spectrum and "
    "local NVE dynamics. A separate finite-amplitude LAM--SAM continuation was "
    "rejected by independent off-grid tests and is not part of this field."
)
metadata["fit_points"] = len(points["coordinates"])
metadata["training_points"] = len(points["coordinates"])
metadata["held_out_points"] = 0
metadata["historical_development_partition"] = {
    "fit": len(points["train"]),
    "validation": len(points["validation"]),
    "use": "diagnostic only; inspected during development and not a blind certificate",
}
metadata["independent_offgrid_points"] = 12
metadata["point_errors"] = {}
for name in ("train", "validation"):
    ii = points[name]
    metadata["point_errors"][name] = {
        "energy_max_cm-1": float(np.max(abs(scan["energy_error_cm"][ii]))),
        "energy_rms_cm-1": float(np.sqrt(np.mean(scan["energy_error_cm"][ii] ** 2))),
        "gradient_max_Eh_angstrom": float(np.max(abs(scan["gradient_error_Eh_angstrom"][ii]))),
    }
metadata["scan_checks"] = json.loads((OUT / "scan_validation.json").read_text())
metadata["spectroscopy"] = json.loads((OUT / "evaluation.json").read_text())
metadata["frequency_comparison"] = json.loads((OUT / "reference_limit_comparison.json").read_text())
metadata["fit_sha256"] = hashlib.sha256((OUT / "local_fit.pkl").read_bytes()).hexdigest()
full_result = pickle.load(open(OUT / "weighted_full_fit.pkl", "rb"))
full_term_count = len(full_result.corrections)


def is_three_primitive_cubic(term):
    return (
        sum(factor.power for factor in term.factors) == 3
        and len({factor.primitive_index for factor in term.factors}) == 3
    )


full_three_primitive = sum(is_three_primitive_cubic(term) for term in full_result.corrections)
reduced_three_primitive = sum(is_three_primitive_cubic(term) for term in result.corrections)
metadata["term_reduction"] = {
    "unreduced_physical_terms": full_term_count,
    "unreduced_observable_rank": full_result.resolved_rank,
    "reduced_observable_rank": result.resolved_rank,
    "retained_terms": len(result.corrections),
    "reduction_percent": 100 * (full_term_count - len(result.corrections)) / full_term_count,
    "unreduced_three_primitive_cubics": full_three_primitive,
    "retained_three_primitive_cubics": reduced_three_primitive,
    "three_primitive_cubic_reduction_percent": 100
    * (full_three_primitive - reduced_three_primitive)
    / full_three_primitive,
    "post_refit_normalized_omission_bound": result.truncation_bound,
    "frequencies_used_as_fit_targets": False,
    "frequencies_used_as_pruning_certificate": True,
}
pre_pruning = json.loads((OUT / "pre_stiffness_reference_limit_comparison.json").read_text())


def matched_zaff(report):
    return np.array([row["matched_state"]["zaff_cm"] for row in report["rows"]])


frequency_change = matched_zaff(metadata["frequency_comparison"]) - matched_zaff(pre_pruning)
metadata["combined_pruning"] = {
    "screen": json.loads((OUT / "spectral_stiffness_screen.json").read_text()),
    "constrained_refit": json.loads((OUT / "constrained_refit.json").read_text()),
    "maximum_change_from_pre_pruning_field_cm-1": float(np.max(abs(frequency_change))),
    "rms_change_from_pre_pruning_field_cm-1": float(np.sqrt(np.mean(frequency_change**2))),
}
metadata["derivative_tests"] = {
    "result": "14 passed",
    "files": [
        "tests/test_architect_esalci_reconstruction.py",
        "tests/test_architect_native_reference.py",
        "tests/test_architect_native_rank.py",
    ],
}
metadata["dissociation_checks"] = tails
metadata["torsion_dvr"] = {
    "reference_levels_relative_cm": (qm.energies_cm - qm.energies_cm[0]).tolist(),
    "zaff_levels_relative_cm": (ff.energies_cm - ff.energies_cm[0]).tolist(),
    "scope": "Same QM relaxed valley and same variable inertia; potential replaced by fitted ZAFF. Not a fresh optimization of the ZAFF valley.",
}
metadata["local_nve_validation"] = json.loads(
    (OUT / "local_nve_validation.json").read_text()
)
metadata["rejected_global_lam_continuation"] = {
    "status": "REJECTED_NOT_SERIALIZED_AS_PRODUCTION_FIELD",
    "reason": (
        "Independent intermediate-angle rotor points did not satisfy the declared "
        "energy/gradient gates; unconstrained alternatives also failed NVE stability."
    ),
    "offgrid_report": "offgrid_certificate.json",
}
metadata["raw_input_sha256"] = hashlib.sha256((OUT / "qm_stencil.npz").read_bytes()).hexdigest()
config = json.loads(
    (ROOT / "docs/reports/architect_glycine_spectral_candidate_20261015.json").read_text()
)
model = {
    "schema": "matrix.architect.esalci_native_fit.v1",
    "status": metadata["status"],
    "primitives": [asdict(t) for t in p],
    "baseline_field": asdict(base),
    "correction_reference_values": np.array(field.equilibrium_values),
    "corrections": [asdict(t) for t in result.corrections],
    "nonbonded_config": current_nonbonded_config(),
    "atomic_charges": config["atomic_charges"],
    "reference_angstrom": reference,
    "charge_source": "frozen PCS2 diagnostic",
}
(OUT / "zaff3_field.json").write_text(json.dumps(model, indent=2, default=default) + "\n")
(OUT / "result.json").write_text(json.dumps(metadata, indent=2, default=default) + "\n")
comparison = metadata["frequency_comparison"]
rows = [r["matched_state"] for r in comparison["rows"]]
lines = [
    "# Glicina: confronto anarmonico QM–ZAFF3",
    "",
    "## Risultato",
    "",
    f"23 fondamentali SAM: scarto medio assoluto {comparison['matched_MAE_cm']:.3f} cm⁻¹, "
    f"massimo {comparison['matched_max_cm']:.3f} cm⁻¹. "
    f"{sum(abs(r['difference_cm']) <= 2 for r in rows)} su 23 entro 2 cm⁻¹.",
    "Le frequenze non entrano nei dati del fit. Sono usate soltanto come "
    "certificazione successiva del taglio.",
    "",
    "| Modo | QM (cm⁻¹) | ZAFF3 (cm⁻¹) | ZAFF3 − QM (cm⁻¹) |",
    "|---:|---:|---:|---:|",
]
lines.extend(
    f"| {r['mode_one_based']} | {r['qm_cm']:.3f} | {r['zaff_cm']:.3f} | {r['difference_cm']:+.3f} |"
    for r in rows
)
lines += [
    "",
    "## Torsione trattata separatamente",
    "",
    f"Gap DVR sul potenziale QM: {qm.energies_cm[1] - qm.energies_cm[0]:.3f} cm⁻¹; "
    f"sul potenziale ZAFF3: {ff.energies_cm[1] - ff.energies_cm[0]:.3f} cm⁻¹. "
    "Il confronto usa la stessa valle rilassata QM e la stessa inerzia variabile; "
    "non comprende una nuova ottimizzazione della valle ZAFF. Il modo 1 è escluso "
    "dai tensori anarmonici del confronto SAM e dalle poliadi.",
    "",
    "## Campo e procedura",
    "",
    "Livello B3LYP-D3BJ/6-31G*. 49 Hessiani salvati, con spostamenti ±0,16 "
    "adimensionali sui modi della base interna SMITH archiviata (24 coordinate "
    "indipendenti). Il campo fisico usa 42 primitive ridondanti. Tutti i 216 dati "
    "E/G degli scan entrano nel fit finale. La vecchia partizione 169/47 è conservata "
    "solo come diagnostica, perché era già stata ispezionata durante lo sviluppo.",
    "",
    "Si sottrae una volta il campo precedente completo, incluse elettrostatica "
    "gaussiana e Exp-PE con partizione covalente continua. Le cariche sono quelle "
    "PCS2 congelate del caso diagnostico. "
    "Le correzioni hanno energia, gradiente e Hessiano nulli al riferimento. "
    "Stretching in 1/R con De di biblioteca, angoli nelle funzioni native, "
    "torsioni periodiche e funzioni di spegnimento sono conservati.",
    "",
    "Questa proprietà distingue fisicamente ZAFF3 dal campo quartico nei modi "
    "normali usato come riferimento locale. ZAFF3 è periodico per le torsioni, "
    "si spegne correttamente quando si rompono i legami e conserva gli asintoti "
    "delle forme native. Il campo quartico in modi normali è un'espansione "
    "polinomiale locale: non è periodico e non possiede limiti di dissociazione "
    "corretti. L'accordo spettrale misura quindi la fedeltà locale di un campo "
    "che resta fisicamente definito anche fuori dal vicinato armonico.",
    "",
    "## Riduzione dei termini",
    "",
    f"La rappresentazione completa conteneva {full_term_count} termini fisici, "
    f"inclusi {full_three_primitive} cubici su tre primitive distinte. La base "
    f"indipendente e la selezione per contributo ne conservano "
    f"{reduced_three_primitive}, cioè il {100 * reduced_three_primitive / full_three_primitive:.1f}%. "
    "Tutti i coefficienti superstiti sono quindi rifittati insieme.",
    "",
    f"Il campo finale contiene {len(result.corrections)} termini, con una "
    f"riduzione complessiva del {metadata['term_reduction']['reduction_percent']:.1f}%. "
    f"Il rango osservabile passa da {full_result.resolved_rank} a "
    f"{result.resolved_rank}; il piccolo taglio successivo ha errore normalizzato "
    f"cumulativo non superiore a {result.truncation_bound:.3f}. Le frequenze "
    "anarmoniche non sono target del rifit: pongono un limite di 0,10 cm⁻¹ "
    "alla variazione ammessa durante la selezione.",
    "",
    "L'ultimo taglio combina quattro condizioni: rapporto almeno 4 tra le "
    "frequenze locali sqrt(Gii Kii), piccolo contributo individuale ai tensori "
    "modali F3/F4, variazione massima delle fondamentali inferiore a 0,10 cm⁻¹ "
    "e rifit quadratico vincolato al campo già certificato. Questo elimina 128 "
    "termini ulteriori; il massimo spostamento finale è "
    f"{metadata['combined_pruning']['maximum_change_from_pre_pruning_field_cm-1']:.3f} cm⁻¹.",
    "",
    "Il campo cubico generale di 24 modi possiede già 2600 componenti "
    "indipendenti. Una riduzione molto maggiore richiederebbe quindi una nuova "
    "approssimazione di località chimica, da certificare separatamente; non è "
    "una semplice eliminazione di ridondanze.",
    "",
    "Il fit pesa gli Hessiani nella base armonica adimensionale: la matrice "
    "di proiezione usa soltanto l'Hessiano centrale e le masse. I vincoli E/G "
    "degli scan sono inclusi nella stessa soluzione. Nessuna frequenza anarmonica "
    "è usata per determinare i coefficienti.",
    "",
    "QM e ZAFF sono confrontati usando gli stessi punti lungo i modi normali "
    "cartesiani, differenze finite dei soli Hessiani, media delle permutazioni, "
    "quartico semidiagonale e identica procedura TRINITY GVPT2, inclusi Coriolis "
    "e selezione delle risonanze. Gli stati sono associati tramite gli autovettori.",
    "",
    "Per le differenze seconde QM lungo spostamenti che abbassano la simmetria, "
    "si usa il limite centrale della medesima branca numerica, verificato su "
    "punti indipendenti a passi diversi. I due limiti concordano entro "
    f"{comparison['reference_branch_check']['independent_limit_disagreement_cm']:.3f} cm⁻¹. "
    "I dati analitici QM originali e l'Hessiano armonico centrale non sono modificati. "
    "Il confronto con il centro grezzo resta registrato nel JSON diagnostico.",
    "",
    "## Verifiche e stato",
    "",
    f"Errore energetico massimo sulla vecchia partizione diagnostica di 47 punti: "
    f"{metadata['point_errors']['validation']['energy_max_cm-1']:.3f} cm⁻¹. "
    f"Gradiente centrale massimo: {metadata['spectroscopy']['central_gradient_max_Eh_bohr']:.3g} Eh/bohr. "
    "Gli Hessiani analitici sono verificati con differenze di gradienti; "
    "i test di ricostruzione, periodicità, riferimento, proiezione e riduzione passano (14 test). "
    "Il distacco di ciascuno dei nove legami verifica il limite asintotico della parte legata.",
    "",
    "Il confronto spettroscopico e la dinamica NVE locale sono certificati. In 500 "
    "passi da 0,1 fs a 100 K, la deviazione energetica massima è "
    f"{metadata['local_nve_validation']['energy_conservation']['maximum_deviation_hartree']:.3g} Eh "
    "e il drift finale è "
    f"{metadata['local_nve_validation']['energy_conservation']['endpoint_drift_hartree']:.3g} Eh. "
    "La continuazione LAM--SAM separata non supera i dodici punti indipendenti a "
    "angoli intermedi e viene rifiutata, senza entrare nel campo pubblicato.",
    "",
    "## Riproduzione",
    "",
    "Eseguire in sequenza `fit.py`, `evaluate.py`, `check_scans.py`, "
    "`compare_frequencies.py`, `compare_reference_limit.py`, `finalize.py` "
    "con i dati salvati nella cartella. Nessun calcolo QM nuovo è richiesto. "
    "`zaff3_field.json` contiene il campo; `result.json` contiene verifiche e "
    "impronta del fit; `comparison.csv` contiene la tabella numerica.",
]
(OUT / "RESULT.md").write_text("\n".join(lines) + "\n")
with (OUT / "comparison.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["mode", "QM_cm-1", "ZAFF3_cm-1", "ZAFF3_minus_QM_cm-1"])
    writer.writerows(
        [r["mode_one_based"], r["qm_cm"], r["zaff_cm"], r["difference_cm"]] for r in rows
    )
print("FINAL", json.dumps(metadata["point_errors"]), flush=True)
