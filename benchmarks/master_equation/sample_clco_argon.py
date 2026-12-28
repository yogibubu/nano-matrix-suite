"""Select electronic reference geometries for the ClCO–Ar collision field."""
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import socket

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from matrix_architect.model import BOHR_TO_ANGSTROM as BOHR_A
from matrix_architect.noble_gas_collision import Zaff0NobleGasCollision
from matrix_architect.seed_compiler import compile_zaff_seed_model
from matrix_cypher.solvent import FastClusteringConfig, cluster_phase_space
from matrix_mifune.cartesian import (
    AMU_TO_ELECTRON_MASS, KB_HARTREE_PER_KELVIN, CartesianState, VelocityVerlet,
)

ATOMS = ("Cl", "C", "O", "Ar")
MASSES = np.array([34.9688527, 12., 15.99491462, 39.96238312]) * AMU_TO_ELECTRON_MASS
CM_PER_HARTREE = 219474.6313705
B_EDGES_ANGSTROM = (0., 2.5, 4.5, 6.5, 9.)
LAUNCH_ANGSTROM = 12.
STEP_FS = .25
SEED = 2601109
REPLICAS = 3
BATCH = Path("trajectory_chunks")


def molecular_setup():
    angle = np.deg2rad(129.1)
    published = np.array([[1.80*np.cos(angle), 1.80*np.sin(angle), 0.],
                          [0., 0., 0.], [1.15, 0., 0.]])
    seed = compile_zaff_seed_model(ATOMS[:3], published)
    if seed["topology_bonds"] != [[0, 1], [1, 2]]:
        raise ValueError("ORACLE did not recover the chlorocarbonyl topology")
    potential = Zaff0NobleGasCollision(seed, "Ar")

    def objective(vector):
        isolated = potential.molecule.evaluate(vector.reshape(3, 3)*BOHR_A)
        return isolated.energy_hartree, isolated.gradient_hartree_per_bohr.ravel()

    opt = minimize(objective, published.ravel()/BOHR_A, jac=True, method="BFGS",
                   options={"gtol": 1.e-7})
    if not opt.success:
        raise ValueError(f"isolated ZAFF0 minimum failed: {opt.message}")
    return potential, opt.x.reshape(3, 3), published/BOHR_A, float(opt.fun)


def momentum_basis(xyz, masses):
    root = np.sqrt(masses)
    center = np.average(xyz, axis=0, weights=masses)
    translation = (np.eye(3)[:, None, :]*root[None, :, None]).reshape(3, -1)
    rotation = (np.cross(np.eye(3)[:, None, :], (xyz-center)[None, :, :])
                * root[None, :, None]).reshape(3, -1)
    _, _, vectors = np.linalg.svd(np.vstack((translation, rotation)))
    sign, log_det = np.linalg.slogdet(rotation @ rotation.T)
    if sign <= 0:
        raise ValueError("singular molecular inertia")
    return vectors[6:], .5*log_det


def trajectory(task):
    from matrix_mifune.cartesian import FEMTOSECOND_TO_ATOMIC_TIME

    temperature, launch, annulus, replica = task
    path = BATCH / f"{temperature}-{launch}-{annulus}-{replica}.json"
    if path.is_file():
        return str(path)
    rng = np.random.default_rng([SEED, temperature, launch, annulus, replica])
    potential, minimum, published, minimum_energy = molecular_setup()
    ma, mb = MASSES[:3].sum(), MASSES[3]
    mt = ma + mb
    reduced = ma*mb/mt
    radius = LAUNCH_ANGSTROM/BOHR_A
    thermal_energy = KB_HARTREE_PER_KELVIN*temperature
    internal_masses = MASSES[:3]
    energy = lambda x: potential.molecule.evaluate(x*BOHR_A).energy_hartree
    target = minimum_energy + (2800., 3400.)[min(launch, 1)]/CM_PER_HARTREE
    if launch < 2:
        xyz = minimum.copy()

        def log_weight(geometry):
            kinetic = target - energy(geometry)
            if kinetic <= 0:
                return -np.inf
            _, inertia = momentum_basis(geometry, internal_masses)
            return .5*np.log(kinetic) - inertia

        logp = log_weight(xyz)
        for _ in range(800):
            candidate = xyz.copy()
            candidate[rng.integers(3)] += rng.normal(0., .045, 3)
            trial = log_weight(candidate)
            if np.log(rng.random()) < trial - logp:
                xyz, logp = candidate, trial
    else:
        xyz = published.copy()
        target = energy(xyz) + 1.5*thermal_energy
    basis, _ = momentum_basis(xyz, internal_masses)
    p = rng.normal(size=3) @ basis
    p *= np.sqrt(2*(target-energy(xyz))/(p @ p))
    orientation = Rotation.random(random_state=rng)
    xyz = orientation.apply(xyz-np.average(xyz, axis=0, weights=internal_masses))
    velocity = orientation.apply(p.reshape(3, 3)/np.sqrt(internal_masses)[:, None])

    b0, b1 = np.asarray(B_EDGES_ANGSTROM[annulus:annulus+2])/BOHR_A
    b = np.sqrt(rng.uniform(b0*b0, b1*b1))
    azimuth = rng.uniform(0., 2*np.pi)
    displacement = np.array([b*np.cos(azimuth), b*np.sin(azimuth), -np.sqrt(radius**2-b**2)])
    speed = np.sqrt(2*thermal_energy*rng.gamma(2.)/reduced)
    relative_v = np.array([0., 0., speed])
    xyz = np.vstack((xyz-mb/mt*displacement, ma/mt*displacement))
    velocity = np.vstack((velocity-mb/mt*relative_v, ma/mt*relative_v))
    evaluation = potential.energy_gradient(xyz)
    state = CartesianState(xyz, velocity, MASSES, np.ones(4, dtype=bool),
                           evaluation.energy_hartree, evaluation.gradient_hartree_per_bohr)
    initial = evaluation.energy_hartree + .5*np.sum(MASSES[:, None]*velocity**2)
    angular = np.sum(np.cross(xyz, MASSES[:, None]*velocity), axis=0)
    integ = VelocityVerlet.from_femtoseconds(STEP_FS)
    free_fs = 2*radius/speed/FEMTOSECOND_TO_ATOMIC_TIME
    max_steps = int(max(5000., 3*free_fs)/STEP_FS)
    rows, closest, max_drift, escaped = [], None, 0., False
    stride = int(8./STEP_FS)

    def frame(x, r, step):
        interaction, gradient = potential.interaction_energy_gradient(x)
        return dict(xyz_angstrom=(x*BOHR_A).tolist(), separation_angstrom=r*BOHR_A,
                    time_fs=step*STEP_FS, interaction_hartree=float(interaction),
                    interaction_gradient_hartree_per_bohr=gradient.tolist())

    for i in range(1, max_steps+1):
        state, diag = integ.step(state, potential)
        max_drift = max(max_drift, abs(diag.total_energy_hartree-initial))
        x = state.coordinates_bohr
        v = state.velocities_bohr_per_atomic_time
        d = x[3]-np.average(x[:3], axis=0, weights=internal_masses)
        r = np.linalg.norm(d)
        if closest is None or r*BOHR_A < closest["separation_angstrom"]:
            closest = frame(x, r, i)
        if i % stride == 0 and r*BOHR_A <= 10.:
            rows.append(frame(x, r, i))
        if r >= radius and d @ (v[3]-np.average(v[:3], axis=0, weights=internal_masses)) > 0:
            escaped = True
            break
    final_angular = np.sum(np.cross(state.coordinates_bohr,
                                   MASSES[:, None]*state.velocities_bohr_per_atomic_time), axis=0)
    angular_drift = np.linalg.norm(final_angular-angular)
    payload = dict(task=task, impact_angstrom=b*BOHR_A, escaped=escaped,
                   initial_internal_energy_cm=(target-minimum_energy)*CM_PER_HARTREE,
                   energy_drift_cm=max_drift*CM_PER_HARTREE, angular_drift_hbar=float(angular_drift),
                   closest=closest, frames=rows)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(payload, allow_nan=False)+"\n")
    temporary.replace(path)
    return str(path)


def select(*, require_complete=True):
    atom_pairs = tuple(itertools.combinations(range(4), 2))
    records = [json.loads(p.read_text()) for p in sorted(BATCH.glob("*.json"))]
    expected = 2*3*(len(B_EDGES_ANGSTROM)-1)*REPLICAS
    if require_complete and len(records) != expected:
        raise ValueError(f"{expected} complete trajectories required, found {len(records)}")
    categories = {"training": [], "holdout": []}
    for row in records:
        temperature, launch, annulus, replica = row["task"]
        if not row["escaped"] or row["energy_drift_cm"] > 15. or row["angular_drift_hbar"] > 1.e-5:
            continue
        closest = row["closest"]
        frames = [closest]
        for offset in (.6, 1.5, 3.):
            if row["frames"]:
                frames.append(min(row["frames"], key=lambda f: abs(
                    f["separation_angstrom"]-closest["separation_angstrom"]-offset)))
        for f in {frame["time_fs"]: frame for frame in frames}.values():
            categories["holdout" if replica == 2 else "training"].append(
                dict(f, trajectory=row["task"], temperature_K=temperature, launch_class=launch,
                     impact_annulus=annulus))
    output = {}
    for role, budget in (("training", 16), ("holdout", 6)):
        frames = categories[role]
        xyz = np.asarray([f["xyz_angstrom"] for f in frames])
        distances = np.column_stack([np.linalg.norm(xyz[:, i]-xyz[:, j], axis=1) for i, j in atom_pairs])
        # Covalent distortions are resolved more finely than the three gas distances.
        descriptors = distances / np.array([.10, .15, .6, .10, .6, .6])
        near_far = np.digitize(np.min(distances[:, (2, 4, 5)], axis=1), [3., 4.5, 6.5])
        labels = np.column_stack(([int(f["launch_class"] == 2) for f in frames], near_far))
        clustering = cluster_phase_space(descriptors, partition_signatures=labels,
                                         geometric_rms_threshold=.7,
                                         config=FastClusteringConfig(random_seed=SEED))
        representatives = np.asarray(clustering.representative_frame_indices, dtype=int)
        chosen = []
        for label in sorted(set(map(tuple, labels[representatives]))):
            available = representatives[np.all(labels[representatives] == label, axis=1)]
            if len(chosen) < budget:
                chosen.append(int(available[np.argmin([frames[i]["interaction_hartree"]
                                                        for i in available])]))
        while len(chosen) < min(budget, len(representatives)):
            available = representatives[~np.isin(representatives, chosen)]
            nearest = np.min(np.linalg.norm(descriptors[available, None]-descriptors[chosen], axis=2), axis=1)
            chosen.append(int(available[np.argmax(nearest)]))
        output[role] = [dict(frames[i], id=f"{role}-{j:02d}") for j, i in enumerate(chosen, 1)]
        output[role+"_audit"] = dict(frames=len(frames), clusters=len(representatives),
                                     partition_counts=[{"partition": list(map(int, v)),
                                                        "frames": int(np.sum(np.all(labels==v, axis=1)))}
                                                       for v in sorted(set(map(tuple, labels)))])
    eligible = [r for r in records if r["escaped"] and r["energy_drift_cm"] <= 15.
                and r["angular_drift_hbar"] <= 1.e-5]
    potential, minimum, published, minimum_energy = molecular_setup()
    output.update(atoms=ATOMS, host=socket.getfqdn(), launched=expected, completed=len(records),
                  eligible=len(eligible), max_energy_drift_cm=max(r["energy_drift_cm"] for r in eligible),
                  max_angular_drift_hbar=max(r["angular_drift_hbar"] for r in eligible),
                  launch_distance_angstrom=LAUNCH_ANGSTROM, timestep_fs=STEP_FS,
                  impact_edges_angstrom=B_EDGES_ANGSTROM, gas_charge_e=0.,
                  dispersion_c6_hartree_bohr6=[p.c6_hartree_bohr6 for p in potential.pairs],
                  isolated_zaff0_minimum_angstrom=(minimum*BOHR_A).tolist(),
                  isolated_published_angstrom=(published*BOHR_A).tolist(),
                  isolated_zaff0_minimum_hartree=minimum_energy,
                  scope="representative geometries for electronic acquisition, not kinetic coefficients")
    temp = Path("selected_geometries.partial")
    temp.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    temp.replace("selected_geometries.json")


def main():
    if socket.getfqdn() != "oracle.sns.it":
        raise SystemExit("verified Oracle required for production trajectories")
    BATCH.mkdir(exist_ok=True)
    molecular_setup()  # Warm up the analytic potential before creating workers.
    tasks = list(itertools.product((200, 250), range(3), range(len(B_EDGES_ANGSTROM)-1),
                                   range(REPLICAS)))
    with ProcessPoolExecutor(max_workers=8) as pool:
        for completed in pool.map(trajectory, tasks):
            print(completed, flush=True)
    select()


if __name__ == "__main__":
    main()
