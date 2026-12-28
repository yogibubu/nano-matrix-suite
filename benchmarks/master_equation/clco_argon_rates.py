"""Oracle MIFUNE benchmark for the low-pressure Cl + CO (+Ar) limit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import socket

import numpy as np
from scipy.constants import atomic_mass, Boltzmann, h
from scipy.spatial.transform import Rotation
from scipy.special import gamma

from matrix_mifune.cartesian import (
    AMU_TO_ELECTRON_MASS, AnalyticEvaluation, CartesianState,
    FEMTOSECOND_TO_ATOMIC_TIME, VelocityVerlet,
)
from matrix_zaff.dispersion_tail import ExpPEDispersionPair
from sample_clco_argon import BOHR_A, CM_PER_HARTREE, MASSES

# Cobos and Croce, doi:10.1515/zpch-2015-0608, Table 2 and Sec. 4.1.
D0_CM = 6.9 * 349.755088
EDGES_A = np.array([0., 3., 5., 7., 9., 11., 13., 15., 17.])
HC_OVER_K_CM = 1.4387768775
PAIRS = np.array([[0, 1], [1, 2], [0, 2]])
SEED = 814091
CONTEXT = None


class CollisionPotential:
    """Use the revDSD local molecular Hessian and a neutral analytic Ar field."""

    def __init__(self, isolated, fit):
        self.xyz = np.asarray(isolated["coordinates_bohr"], float)
        self.xyz -= np.average(self.xyz, axis=0, weights=MASSES[:3])
        x, y = PAIRS.T
        vectors = self.xyz[x] - self.xyz[y]
        self.distances = np.linalg.norm(vectors, axis=1)
        b = np.zeros((3, 3, 3))
        b[np.arange(3), x] = vectors / self.distances[:, None]
        b[np.arange(3), y] = -b[np.arange(3), x]
        b = b.reshape(3, 9)
        inverse = np.linalg.pinv(b)
        hessian = np.asarray(isolated["hessian_hartree_per_bohr2"])
        self.force_constants = inverse.T @ hessian @ inverse
        root_mass = np.repeat(np.sqrt(MASSES[:3]), 3)
        rebuilt = b.T @ self.force_constants @ b
        if np.linalg.norm(rebuilt - hessian) / np.linalg.norm(hessian) > 5e-4:
            raise ValueError("stationary local distance Hessian failed Cartesian reconstruction")
        eig, modes = np.linalg.eigh(rebuilt / root_mass[:, None] / root_mass[None, :])
        self.frequencies_cm = np.sqrt(eig[-3:]) * CM_PER_HARTREE
        self.vibrations = modes[:, -3:] / root_mass[:, None]
        self.displacements = self.vibrations / np.sqrt(eig[-3:])
        rotation = np.cross(np.eye(3)[:, None, :], self.xyz[None, :, :])
        weighted = (rotation * np.sqrt(MASSES[:3])[None, :, None]).reshape(3, 9)
        _, singular, vectors = np.linalg.svd(weighted, full_matrices=False)
        self.rotations = vectors.T / root_mass[:, None]
        self.rotational_constants_cm = CM_PER_HARTREE / (2 * singular**2)
        self.pairs = tuple(ExpPEDispersionPair(p["epsilon_hartree"], p["r_min_bohr"])
                           for p in fit["pairs"])

    def isolated(self, xyz):
        x, y = PAIRS.T
        vectors = xyz[x] - xyz[y]
        distances = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
        dq = distances - self.distances
        force = self.force_constants @ dq
        gradients = force[:, None] * vectors / distances[:, None]
        a, b, c = gradients
        return .5 * float(dq @ force), np.array([a+c, b-a, -b-c])

    def interaction(self, xyz):
        vectors = xyz[:3] - xyz[3]
        distances = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
        values = [p.energy_gradient(d) for p, d in zip(self.pairs, distances)]
        energy, radial = np.asarray(values).T
        gradient = vectors * (radial / distances)[:, None]
        return energy.sum(), gradient

    def energy_gradient(self, xyz):
        local, gradient = self.isolated(xyz[:3])
        pair, force = self.interaction(xyz)
        return AnalyticEvaluation(local + pair, np.vstack((gradient + force, -force.sum(axis=0))))


def internal(potential, xyz, velocities):
    mass = MASSES[:3]
    center = mass @ xyz / mass.sum()
    v = velocities - mass @ velocities / mass.sum()
    p = mass[:, None] * v
    return potential.isolated(xyz)[0] + .5 * np.sum(p*v), np.linalg.norm(np.cross(xyz-center, p).sum(0))


def threshold(j):
    return D0_CM + .0229 * j ** (2 / 1.16)


def initialize(isolated, fit, out, count, retry_unresolved=False, refine_thresholds=False):
    global CONTEXT
    CONTEXT = CollisionPotential(isolated, fit), out, count, retry_unresolved, refine_thresholds


def qualified(row):
    return not row["excited"] or (
        row["escaped"] and row["energy_drift_cm"] <= 15 and row["angular_drift_hbar"] <= 1.e-6
        and row["asymptote_error_cm"] <= .1
    )


def trajectory(task):
    potential, out, count, retry_unresolved, refine_thresholds = CONTEXT
    temperature, annulus, index = task
    path = out / f"{temperature}-{annulus}-{index}.json"
    step_fs = .25
    extension = 1
    if path.exists():
        previous = json.loads(path.read_text())
        gap = previous["energy_cm"] + previous["delta_cm"] - threshold(previous["j_final"])
        uncertain = (previous["excited"] and abs(gap) <=
                     previous["energy_drift_cm"] + previous["asymptote_error_cm"])
        if refine_thresholds and uncertain and previous.get("step_fs", .25) > .0625:
            archive = path.with_suffix(".coarse_timestep")
            step_fs = .0625
        elif retry_unresolved and not qualified(previous):
            archive = path.with_suffix(".first_attempt")
            if previous["energy_drift_cm"] > 15:
                step_fs /= 2
        else:
            return
        if not archive.exists():
            archive.write_text(path.read_text())
        extension = 4
    rng = np.random.default_rng([SEED, *task])
    kt_cm = temperature / HC_OVER_K_CM
    # Stratify the excess energy above the J=0 threshold and reweight the energy proposal.
    u = (index + rng.random()) / count
    scale = .55 * kt_cm
    energy_cm = D0_CM - scale * np.log1p(-u)
    energy = energy_cm / CM_PER_HARTREE
    phase = rng.normal(size=9)
    phase *= np.sqrt(2 * energy) / np.linalg.norm(phase)
    geometry = potential.xyz + (potential.displacements @ phase[:3]).reshape(3, 3)
    velocity = (potential.vibrations @ phase[3:6] + potential.rotations @ phase[6:]).reshape(3, 3)
    v0 = potential.isolated(geometry)[0]
    if v0 >= energy:
        # Reflect the sampled normal displacement into the finite local well.
        while v0 >= energy:
            geometry = (geometry + potential.xyz) * .5
            v0 = potential.isolated(geometry)[0]
    velocity *= np.sqrt(2*(energy-v0)/np.sum(MASSES[:3, None] * velocity**2))
    initial_energy, initial_j = internal(potential, geometry, velocity)
    radius = 20. / BOHR_A
    b0, b1 = EDGES_A[annulus:annulus+2] / BOHR_A
    b = np.sqrt(rng.uniform(b0**2, b1**2))
    azimuth = rng.uniform(0., 2*np.pi)
    relative = np.array([b*np.cos(azimuth), b*np.sin(azimuth), -np.sqrt(radius**2-b**2)])
    ma, mb = MASSES[:3].sum(), MASSES[3]
    reduced = ma*mb/(ma+mb)
    speed = np.sqrt(2*kt_cm/CM_PER_HARTREE*rng.gamma(2.)/reduced)
    relative_v = np.array([0., 0., speed])
    rotation = Rotation.random(random_state=rng)
    geometry = rotation.apply(geometry - MASSES[:3] @ geometry / ma)
    velocity = rotation.apply(velocity)
    xyz = np.vstack((geometry-mb/(ma+mb)*relative, ma/(ma+mb)*relative))
    vel = np.vstack((velocity-mb/(ma+mb)*relative_v, ma/(ma+mb)*relative_v))
    max_steps = int(extension * max(4000., 4*radius/speed/FEMTOSECOND_TO_ATOMIC_TIME) / step_fs)
    excited = initial_energy*CM_PER_HARTREE >= threshold(initial_j)
    initial_interaction = float(potential.interaction(xyz)[0])
    escaped = False
    max_drift = 0.
    angular_drift = 0.
    final_energy, final_j, final_interaction = initial_energy, initial_j, initial_interaction
    if excited:
        evaluated = potential.energy_gradient(xyz)
        state = CartesianState(xyz, vel, MASSES, np.ones(4, bool),
                               evaluated.energy_hartree, evaluated.gradient_hartree_per_bohr)
        total = evaluated.energy_hartree + .5*np.sum(MASSES[:, None]*vel**2)
        angular = np.cross(xyz, MASSES[:, None]*vel).sum(axis=0)
        integrator = VelocityVerlet.from_femtoseconds(step_fs)
        for _ in range(max_steps):
            state, diag = integrator.step(state, potential)
            max_drift = max(max_drift, abs(diag.total_energy_hartree-total))
            x = state.coordinates_bohr
            v = state.velocities_bohr_per_atomic_time
            displacement = x[3] - MASSES[:3] @ x[:3] / ma
            if displacement @ displacement >= radius**2 and displacement @ (v[3]-MASSES[:3] @ v[:3]/ma) > 0:
                escaped = True
                break
        final_energy, final_j = internal(potential, x[:3], v[:3])
        final_interaction = float(potential.interaction(x)[0])
        angular_drift = np.linalg.norm(np.cross(x, MASSES[:, None]*v).sum(axis=0)-angular)
    result = dict(temperature_K=temperature, annulus=annulus, energy_cm=float(energy_cm),
                  j_initial=float(initial_j), j_final=float(final_j),
                  excited=bool(excited), escaped=escaped, step_fs=step_fs,
                  delta_cm=float((final_energy-initial_energy)*CM_PER_HARTREE),
                  energy_drift_cm=float(max_drift*CM_PER_HARTREE),
                  angular_drift_hbar=float(angular_drift),
                  asymptote_error_cm=float(max(abs(initial_interaction),abs(final_interaction))*CM_PER_HARTREE))
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(result, allow_nan=False) + "\n")
    temporary.replace(path)


def rates(potential, temperature, rows):
    kt_cm = temperature / HC_OVER_K_CM
    masses_amu = MASSES / AMU_TO_ELECTRON_MASS
    ma, mb = masses_amu[:3].sum(), masses_amu[3]
    reduced = ma*mb/(ma+mb)
    speed = np.sqrt(8*Boltzmann*temperature/(np.pi*reduced*atomic_mass))*100
    reduced_reactants = masses_amu[0]*masses_amu[1:3].sum()/ma
    volume = (h**2/(2*np.pi*reduced_reactants*atomic_mass*Boltzmann*temperature))**1.5*1e6
    q_well = (np.prod(kt_cm/potential.frequencies_cm)
              * np.sqrt(np.pi*kt_cm**3/np.prod(potential.rotational_constants_cm)))
    q_co = kt_cm/1.930/(-np.expm1(-2170/kt_cm))
    electronic = 2/(4 + 2*np.exp(-882.35/kt_cm))
    prefactor = volume * q_well / q_co * electronic
    b_limit = []
    records = []
    for row in rows:
        if not qualified(row):
            raise ValueError(f"trajectory failed conservation or asymptote qualification: {row}")
        e = row["energy_cm"]
        # Ratio of the classical rovibrational Boltzmann density to the
        # excess-energy proposal, with exp(+D0/kT) already cancelled.
        w = ((e/kt_cm)**3.5/gamma(4.5)/kt_cm * (.55*kt_cm)
             * np.exp((e-D0_CM)/kt_cm*(1/.55-1)))
        excess = max(0., e-threshold(row["j_initial"]))
        stable = row["excited"] and e+row["delta_cm"] < threshold(row["j_final"])
        records.append((row["annulus"], w, row["excited"], stable, row["delta_cm"], excess))
    data = np.asarray(records)
    excited_weight = np.mean(data[:, 1] * data[:, 2])
    # Match the non-negligible downward event intensity and its first moment.
    # Small energy transfers remain in the direct trajectory coefficient.
    floor = 1.
    def summaries(a, b):
        d = data[data[:,0] == a]
        area = np.pi*(EDGES_A[a+1]**2-EDGES_A[a]**2)*1e-16
        y = d[:,1]*d[:,b]
        return area*y.mean(), area*y.std(ddof=1)/np.sqrt(len(y))

    def exponential(data, area):
        down = (data[:,4] < -floor) & (data[:,2] > 0)
        weight = area*data[:,1]*down
        if weight.sum() == 0:
            return 0., None
        alpha = float(np.average(-data[:,4]-floor, weights=weight))
        alpha = max(alpha, np.finfo(float).tiny)
        coefficient = np.sum(weight*np.exp(-np.maximum(0,data[:,5]-floor)/alpha))
        coefficient /= len(rows)/(len(EDGES_A)-1)
        return coefficient*np.pi*1e-16*speed*prefactor, alpha

    ed_annuli = np.array([
        exponential(data[data[:,0] == a], EDGES_A[a+1]**2 - EDGES_A[a]**2)[0]
        for a in range(len(EDGES_A)-1)
    ])
    for k in range(1,len(EDGES_A)):
        subset = data[data[:,0]<k]
        annulus_weight = np.diff(EDGES_A**2)[subset[:,0].astype(int)]
        ed, alpha = exponential(subset, annulus_weight)
        if alpha is None:
            continue
        rate, errors = np.array([summaries(a,3) for a in range(k)]).T
        k0 = rate.sum()*speed*prefactor
        error = np.linalg.norm(errors)*speed*prefactor
        encounter = np.pi*(EDGES_A[k]*1e-8)**2*speed
        stabilization = rate.sum()*speed/excited_weight
        b_limit.append(dict(b_max_A=float(EDGES_A[k]), encounter_coefficient_cm3_s=float(encounter),
                            stabilization_coefficient_cm3_s=float(stabilization),
                            thermal_stabilization_fraction=float(stabilization/encounter),
                            k0_trajectory_cm6_s=float(k0), k0_trajectory_se_cm6_s=float(error),
                            k0_exponential_down_cm6_s=float(ed), alpha_cm=float(alpha),
                            k0_exponential_down_by_annulus_cm6_s=float(ed_annuli[:k].sum()),
                            last_annulus_k0_cm6_s=float(rate[-1]*speed*prefactor)))
    return b_limit


def paired_rate_interval(potential, temperature, rows, repetitions=256):
    """Resample both estimates together within annulus and incident-energy bands."""
    rng = np.random.default_rng([SEED, temperature, 17])
    strata = []
    for annulus in range(len(EDGES_A)-1):
        annular = [row for row in rows if row["annulus"] == annulus]
        for start in range(0, len(annular), 8):
            strata.append(annular[start:start+8])
    differences = []
    for _ in range(repetitions):
        replica = [stratum[i] for stratum in strata
                   for i in rng.integers(len(stratum), size=len(stratum))]
        end = rates(potential, temperature, replica)[-1]
        direct = end["k0_trajectory_cm6_s"]
        differences.append([end["k0_exponential_down_cm6_s"] - direct,
                            end["k0_exponential_down_by_annulus_cm6_s"] - direct])
    interval = np.percentile(differences, [2.5, 97.5], axis=0).T.tolist()
    return dict(repetitions=repetitions, pooled_difference_95_percent_cm6_s=interval[0],
                annular_difference_95_percent_cm6_s=interval[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("electronic", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--per-annulus", type=int, default=64)
    parser.add_argument("--retry-unresolved", action="store_true")
    parser.add_argument("--refine-thresholds", action="store_true")
    args = parser.parse_args()
    if socket.getfqdn() != "oracle.sns.it":
        raise SystemExit("verified Oracle required for production trajectories")
    isolated = json.loads(args.electronic.read_text())["isolated"]
    fit = json.loads(args.fit.read_text())
    if not fit["qualified"]:
        raise SystemExit("the held-out interaction fit did not qualify for production dynamics")
    out = args.output / "trajectories"
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(t, a, i) for i in range(args.per_annulus) for t in (200,250)
             for a in range(len(EDGES_A)-1)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(isolated,fit,out,args.per_annulus,args.retry_unresolved,
                                       args.refine_thresholds)) as pool:
        for i, _ in enumerate(pool.map(trajectory,tasks,chunksize=1),1):
            if i % 48 == 0:
                print(f"{i}/{len(tasks)} complete", flush=True)
    potential = CollisionPotential(isolated,fit)
    rows = [json.loads((out / ("%s-%s-%s.json" % task)).read_text()) for task in tasks]
    limits = {str(t): rates(potential,t,[r for r in rows if r["temperature_K"] == t])
              for t in (200,250)}
    convergence = {}
    for temperature, records in limits.items():
        if len(records) < 3:
            convergence[temperature] = dict(qualified=False)
            continue
        final = records[-1]["k0_trajectory_cm6_s"]
        increments = [row["last_annulus_k0_cm6_s"] for row in records[-2:]]
        standard_error = records[-1]["k0_trajectory_se_cm6_s"]
        ed_values = np.array([row["k0_exponential_down_cm6_s"] for row in records[-3:]])
        ed_change = float(np.max(abs(np.diff(ed_values))) / ed_values[-1])
        annular = np.array([row["k0_exponential_down_by_annulus_cm6_s"] for row in records[-3:]])
        annular_change = float(np.max(abs(np.diff(annular))) / annular[-1])
        convergence[temperature] = dict(
            qualified=bool(final > 0 and max(increments) <= .05*final
                           and standard_error <= .20*final),
            last_annulus_increments_cm6_s=increments,
            exponential_down_max_last_relative_change=ed_change,
            exponential_down_qualified=ed_change <= .05,
            exponential_down_by_annulus_max_last_relative_change=annular_change,
            exponential_down_by_annulus_qualified=annular_change <= .05,
        )
    result = dict(trajectories=len(rows), dissociation_threshold_cm=D0_CM,
                  fine_timestep_checks=sum(r.get("step_fs") == .0625 for r in rows),
                  frequencies_cm=potential.frequencies_cm.tolist(),
                  model="single-collision low-pressure limit; local revDSD well and published centrifugal threshold",
                  ed_model="matched downward-event rate and mean jump beyond 1 cm-1; energy transfer only",
                  impact_convergence=convergence, rates=limits,
                  paired_difference={str(t): paired_rate_interval(
                      potential, t, [r for r in rows if r["temperature_K"] == t]
                  ) for t in (200,250)})
    temporary = args.output / "rates.partial"
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    temporary.replace(args.output/"rates.json")


if __name__ == "__main__":
    main()
