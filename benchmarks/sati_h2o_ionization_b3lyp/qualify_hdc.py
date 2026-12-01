"""Bounded qualification of the general HDC completion; reuses existing GDV data."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[1]
sys.path[:0] = [str(p) for p in (REPOSITORY / "packages").glob("*/src")]
from time import perf_counter
import hashlib
import json
import numpy as np
from compare import read, make_model
from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import (
    solve_sam_hdcpt2,
    sam_polynomial_operator,
    hdc_transition_spectrum,
    sam_thermal_populations,
    hdc_vibronic_ti,
    sam_vpt2_wavefunction,
    audit_sam_hdc_convergence,
)
from matrix_trinity.vibronic_workflow import vibronic_json_value


def ir_operator(data, modes, solved):
    n = len(data.harmonic_frequencies_cm)
    derivative = np.asarray(data.dipole_derivatives_au_per_bohr).reshape(-1, 3).T
    masses = np.repeat(np.sqrt(data.masses_amu), 3)
    displacement = (modes.T / masses[:, None]) * (
        HESSIAN_EIGENVALUE_TO_CM / np.sqrt(CM_PER_HARTREE) / np.sqrt(data.harmonic_frequencies_cm)
    )[None, :]
    gradient = derivative @ displacement
    terms = [(data.dipole_moment_au, ())] + [(gradient[:, i], (("q", i),)) for i in range(n)]
    return sam_polynomial_operator(solved, terms)


def main():
    started = perf_counter()
    di, fi, ui, pi = read("h2o")
    df, ff, uf, pf = read("h2o_plus")
    model = make_model(di, df, ui, uf)
    convergence = []
    last = None
    audits = []
    for cutoff in (6, 8, 10, 12, 14, 16, 18):
        before = perf_counter()
        si = solve_sam_hdcpt2(fi, maximum_total_quanta=cutoff, workers=2)
        sf = solve_sam_hdcpt2(ff, maximum_total_quanta=cutoff, workers=2)
        convergence.append(
            dict(
                cutoff=cutoff,
                basis_size=len(si.basis),
                seconds=perf_counter() - before,
                initial_low_energies_cm=si.energies_cm[:6],
                final_low_energies_cm=sf.energies_cm[:6],
            )
        )
        if last is not None:
            audits.append(
                dict(
                    cutoff=cutoff,
                    initial=audit_sam_hdc_convergence(last[0], si, levels=list(range(6))),
                    final=audit_sam_hdc_convergence(last[1], sf, levels=list(range(6))),
                )
            )
        last = (si, sf)
        if cutoff == 16:
            overlap_solutions = (si, sf)
    si, sf = overlap_solutions
    # Complete finite-basis eigenstates; no harmonic occupation label is imposed.
    spectra = []
    for data, field, modes, solved in ((di, fi, ui, si), (df, ff, uf, sf)):
        bare = ir_operator(data, modes, solved)
        populations = sam_thermal_populations(solved, 500.0)
        spectrum = hdc_transition_spectrum(
            solved,
            solved,
            bare,
            initial_levels=[0, 1, 2],
            final_levels=list(range(8)),
            initial_populations=populations[:3],
        )
        all_targets = hdc_transition_spectrum(solved, solved, bare)
        closure = np.sum(all_targets["strengths"])
        direct = float(np.sum(abs(np.einsum("fic,i->fc", bare, solved.eigenvectors[:, 0])) ** 2))
        if abs(closure - direct) > 2.0e-12:
            raise AssertionError("vibrational closure")
        spectra.append(
            dict(
                temperature_K=500.0,
                operator="GDV harmonic Cartesian dipole derivatives transported to dimensionless modal q; no higher electrical derivatives",
                spectrum=spectrum,
                ground_closure_error=abs(closure - direct),
                ground_vpt2_energy_cm=float(
                    sam_vpt2_wavefunction(field, (0, 0, 0)).energy_orders_cm.sum()
                ),
            )
        )
    # Two nested overlap supports, with the same selected physical branches.
    intensity_convergence = []
    previous_vib = None
    for cutoff in (14, 16):
        before = perf_counter()
        vib = hdc_vibronic_ti(
            model,
            fi,
            ff,
            maximum_total_quanta=cutoff,
            final_levels=list(range(6)),
            initial_levels=[0, 1],
            initial_populations=sam_thermal_populations(si, 500.0)[:2],
            operator="FC",
            workers=2,
            maximum_integrals=3000000,
            integral_batch_size=1024,
        )
        entry = dict(cutoff=cutoff, seconds=perf_counter() - before)
        if previous_vib is not None:
            entry["maximum_amplitude_change"] = float(
                np.max(abs(vib["amplitudes"] - previous_vib["amplitudes"]))
            )
            entry["maximum_strength_change"] = float(
                np.max(abs(vib["strengths"] - previous_vib["strengths"]))
            )
        intensity_convergence.append(entry)
        previous_vib = vib
    legacy = []
    for cutoff in (16, 18):
        comparison = solve_sam_hdcpt2(
            ff,
            maximum_total_quanta=cutoff,
            workers=2,
            formulation="quartic_variational",
            allow_unbounded_quartic=True,
        )
        legacy.append(dict(cutoff=cutoff, cation_low_energies_cm=comparison.energies_cm[:6]))
    passed = (
        audits[-1]["initial"]["passed"]
        and audits[-1]["final"]["passed"]
        and intensity_convergence[-1]["maximum_amplitude_change"] < 1.0e-6
    )
    if not passed:
        raise AssertionError("normal-form local-spectrum qualification did not converge")
    differences = {
        name: float(np.max(abs(np.asarray(convergence[-1][name]) - convergence[-2][name])))
        for name in ("initial_low_energies_cm", "final_low_energies_cm")
    }
    report = dict(
        schema="matrix.sati.h2o_hdc_completion_qualification.v1",
        sources=dict(h2o=pi, h2o_plus=pf),
        convergence=convergence,
        audits=audits,
        qualification_status="local_normal_form_energies_wavefunctions_and_hot_bands_converged",
        practical_low_manifold_qualification_passed=bool(passed),
        intensity_convergence=intensity_convergence,
        intensity_amplitude_change_tolerance=1.0e-6,
        legacy_quartic_variational_comparison=legacy,
        global_quartic_pes_confinement_claimed=False,
        last_cutoff_low_energy_change_cm=differences,
        vibrational=spectra,
        vibronic=vib,
        elapsed_seconds=perf_counter() - started,
        scope="Order-consistent local spectroscopic normal form from unchanged signed quartic QFF. Finite-model IR with harmonic electrical derivatives and nuclear FC ionization hot bands. No global PES confinement, Coriolis, absolute photoionization cross section or conventional pair-additive HDCPT2 identity.",
        code_sha256={
            str(p.relative_to(REPOSITORY)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                REPOSITORY / "packages/matrix-trinity/src/matrix_trinity/hdc_hamiltonian.py",
                REPOSITORY / "packages/matrix-trinity/src/matrix_trinity/vibronic_hdcpt2.py",
                Path(__file__),
            )
        },
    )
    (ROOT / "hdc_qualification.json").write_text(
        json.dumps(vibronic_json_value(report), indent=2, allow_nan=False) + "\n"
    )
    print("last energy changes cm^-1", differences)
    print("last intensity changes", intensity_convergence[-1])
    print("qualification", passed)
    print("elapsed seconds", report["elapsed_seconds"])
    print("vibrational ground closure errors", [s["ground_closure_error"] for s in spectra])
    print(
        "initial and final first spacings",
        si.energies_cm[:6] - si.energies_cm[0],
        sf.energies_cm[:6] - sf.energies_cm[0],
    )


if __name__ == "__main__":
    main()
