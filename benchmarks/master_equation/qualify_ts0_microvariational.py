"""Micro-variational TS0 capture from an orientation-resolved radial scan.

The scan contains energies relative to separated reactants for (angle, R)
points.  The script constructs centrifugal thresholds for each J and minimizes
an angular-channel count over R.  It is a TS0 qualification tool: it does not
replace a full VRC-TST state-resolved calculation.
"""
from __future__ import annotations
import argparse, json
import numpy as np
from scipy.constants import c, h, k, atomic_mass
from scipy.integrate import simpson
from scipy.interpolate import PchipInterpolator

def micro_capture(rows, temperature_K=296.0, reduced_mass_amu=10.5881888551,
                  energy_max_cm=30000.0, energy_step_cm=10.0, radial_step=0.05, asymptote_cm=0.0):
    angles = np.array(sorted({float(r["angle"]) for r in rows}), float)
    weights = np.sin(np.deg2rad(angles)); weights /= weights.sum()
    radii = np.array(sorted({float(r["R"]) for r in rows}), float)
    values = {a: [float(r["E"])-asymptote_cm for r in rows if float(r["angle"]) == a] for a in angles}
    profiles = {a: PchipInterpolator(radii, values[a]) for a in angles}
    def potential(R):
        return np.array([float(profiles[a](R) if R <= radii[-1] else 0.0) for a in angles]) * 219474.6313705
    mu = reduced_mass_amu * atomic_mass
    centrifugal_cm = h / (8*np.pi*np.pi*c*100*mu*1e-20)
    energies = np.arange(0.0, energy_max_cm + 0.5*energy_step_cm, energy_step_cm)
    grid_R = np.arange(max(3.5, radii[0]), radii[-1] + 0.5*radial_step, radial_step)
    crp = np.zeros_like(energies)
    max_j = 0
    for J in range(2001):
        thresholds = np.array([potential(R) + centrifugal_cm*J*(J+1)/R**2 for R in grid_R])
        if np.min(thresholds) > energies[-1]:
            break
        channel_weights = weights * (2*J + 1)
        counts = np.stack([((energies[:, None] >= t[None, :]) * channel_weights).sum(axis=1) for t in thresholds])
        crp += counts.min(axis=0)
        max_j = J
    beta = 1.4387768775039338 / temperature_K
    log_v = 1.5*np.log(h*h/(2*np.pi*mu*k*temperature_K)) + np.log(1e6)
    rate = c*100*np.exp(log_v)*simpson(crp*np.exp(-beta*energies), x=energies)
    return {"temperature_K": temperature_K, "angles_deg": angles.tolist(), "angular_weights": weights.tolist(),
            "max_J": max_j, "rate_cm3_molecule_s": float(rate), "crp": crp.tolist(),
            "energy_cm": energies.tolist(), "radial_domain_A": [float(grid_R[0]), float(grid_R[-1])]}

def main():
    p = argparse.ArgumentParser(); p.add_argument("scan_json"); p.add_argument("output_json"); p.add_argument("--temperature", type=float, default=296.0); p.add_argument("--asymptote-cm", type=float, default=-153.82198769619998)
    args = p.parse_args(); result = micro_capture(json.loads(open(args.scan_json).read()), args.temperature, asymptote_cm=args.asymptote_cm)
    json.dump(result, open(args.output_json, "w"), indent=2); print(json.dumps({k: result[k] for k in ("temperature_K", "max_J", "rate_cm3_molecule_s", "radial_domain_A")}))
if __name__ == "__main__": main()
