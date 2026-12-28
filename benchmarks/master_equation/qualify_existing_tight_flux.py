"""Qualify an existing molecular CRP handoff without inventing a missing channel.

This independently reconstructs the canonical integral from the resident
SAM/LAM/rotational CRP. It does not relabel a standalone SCTST spectrum as an
SCTST--SCT continuation, or release a pressure-dependent molecular model.
"""

from pathlib import Path
import hashlib
import json
import subprocess
import sys


def main():
    host = subprocess.check_output(["scutil", "--get", "ComputerName"], text=True).strip()
    if host != "Mac Studio di Vincenzo":
        raise SystemExit("verified Mac Studio required")
    root = Path(__file__).resolve().parents[2]
    job = root / "molecular"
    for path in sorted((root / "packages").glob("*/src")):
        sys.path.insert(0, str(path))
    sys.path.insert(0, str(job / "runtime"))
    import numpy as np
    from scipy.constants import h, k, atomic_mass
    from scipy.integrate import simpson
    from scipy.special import logsumexp
    from matrix_kinetics.master_equation.molecular_inputs import MicrocanonicalFlux
    from matrix_kinetics.rates import C_CM_S, HC_OVER_KB_CM_K
    from qualify_oh_ch3oh_stationary import MASS

    source = job / "tight_flux_inputs"
    ts = source / "output/rate_assembly/R2_TS_1"
    previous = json.loads((ts / "SCTST_rates.json").read_text())
    spectrum = np.load(ts / "statistical_spectra.npz")
    t = np.array(previous["temperatures_K"])
    beta = HC_OVER_KB_CM_K / t
    base = source / "output/rate_assembly"
    meth = json.loads((base / "methanol/statistics.json").read_text())
    oh = json.loads((base / "OH/statistics.json").read_text())
    for result in (meth, oh):
        if result.get("qualified") is not True:
            raise ValueError("qualified reactant statistics required")
    lam = np.load(source / "output/reduced_periodic/methanol/C_O/shared_shape_DVR/modes_none.npz")[
        "levels_cm"
    ]
    origin = float(meth["zero_point_cm"] + oh["zero_point_cm"] + lam[0])
    if not np.isclose(origin, spectrum["energy_cm"][0], rtol=0, atol=1e-8):
        raise ValueError("spectral energy origin does not match the source reactants")
    q = np.array(meth["complete_log_partition"]) + np.array(oh["complete_log_partition"])
    q += logsumexp(-beta[:, None] * lam, axis=1) - np.log(3.0)
    for name in ("methanol", "OH"):
        q += np.load(base / name / "quantum_rotor.npz")["log_partition"]
    mass = MASS[:6].sum() * MASS[-2:].sum() / MASS.sum() * atomic_mass
    volume = (
        1.5 * np.log(h * h / (2 * np.pi * mass * k * t))
        + np.log(1e6)
        - np.log1p(np.exp(-beta * 139.7))
    )
    axis = origin + spectrum["rotated_excitation_cm"]
    names = previous["names"]
    rates = []
    fluxes = []
    for name, curve in zip(names, spectrum["rovibrational_cumulative_probability"], strict=True):
        flux = MicrocanonicalFlux.from_miller(
            dict(
                energies_cm=axis,
                cumulative_probability=curve,
                schema="archived molecular Miller spectrum",
            ),
            reference="CH5O2_VBMM_2023:separated-electronic-fragments",
            included_sectors=("SAM", "LAM", "rotation"),
        )
        fluxes.append(flux)
        rates.append(
            [
                C_CM_S
                * np.exp(volume[i] - q[i] - b * origin)
                * simpson(
                    flux.crp * np.exp(-b * (flux.energy_cm - origin)), x=flux.energy_cm - origin
                )
                for i, b in enumerate(beta)
            ]
        )
    rates = np.array(rates)
    expected = np.array(previous["rates"]) * (
        1 + np.array(previous["microcanonical_canonical_relative_difference"])
    )
    difference = rates / expected - 1
    qualified = bool(np.max(abs(difference)) < 1e-8)
    if not qualified:
        raise ValueError("archived molecular CRP handoff changes its canonical rate")
    folder = job / "output/master_equation"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(
        folder / "R2_standalone_flux.npz",
        energy_cm=axis,
        cumulative_probability=np.array([f.crp for f in fluxes]),
        names=np.array(names),
    )
    report = dict(
        host=host,
        handoff_qualified=qualified,
        production_model_qualified=False,
        available_model="standalone SCTST and anharmonic TST",
        requested_model="SCTST+SCT",
        reason="the transferred standalone spectrum does not contain the requested SCT continuation",
        reference=fluxes[0].reference,
        included_sectors=fluxes[0].included_sectors,
        origin_cm=origin,
        temperatures_K=t.tolist(),
        names=names,
        rates_cm3_molecule_s=rates.tolist(),
        canonical_reconstruction_max_relative_difference=float(np.max(abs(difference))),
        source_sha256={
            str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source.rglob("*")
            if p.is_file()
        },
        new_electronic_jobs=0,
        new_DVR_observations=0,
    )
    (folder / "R2_flux_handoff.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
