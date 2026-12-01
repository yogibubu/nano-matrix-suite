"""Refine a verified fitted field using exact connected target components.

The cached native matrices are reused; no parameter fit is restarted. Graph
separation uses exact operator zeros, without a numerical coupling cutoff.
"""

import argparse
from dataclasses import replace, asdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE / "packages").glob("*/src"))]
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, SonicGVPT2Result
from matrix_trinity.targeted_polyads import refine_sonic_gvpt2_polyads, _encode, _decode


def refine_fit(base):
    base = Path(base)
    out = base / "qualification"
    summary = json.loads((base / "fit_summary.json").read_text())
    req = summary["request"]
    seed = json.loads((base / "assignment_seed.json").read_text())
    raw = json.loads((out / "initial_native_reference.json").read_text(), object_hook=_decode)
    for key in ("frequencies_cm", "deperturbed_cm", "energies_cm", "fundamentals_cm"):
        raw[key] = np.array(raw[key])
    raw["states"] = tuple(map(tuple, raw["states"]))
    reference = SonicGVPT2Result(**raw)
    arrays = np.load(base / "dual_level_field.npz")
    field = SonicVPT2Input(
        *(arrays[k] for k in ("f2", "f3", "f4", "g0", "g1", "g2")),
        float(arrays["pseudopotential_cm"]),
        quartic_coverage="semidiagonal",
        symmetry_actions=tuple(arrays["symmetry_actions"]),
    )
    checks = json.loads((out / "native_field_checks.json").read_text())
    digest = hashlib.sha256((base / "dual_level_field.npz").read_bytes()).hexdigest()
    if checks.get("field_sha256") != digest:
        raise ValueError("cached native matrices have no matching field hash")
    mapping = np.array(seed["mode_map_base_to_fitted_zero_based"])
    n = len(mapping)

    def mapped(s):
        a = np.zeros(n, int)
        a[mapping] = s
        return tuple(map(int, a))

    targets = [mapped(t["target"]) for t in seed["targets"]]
    states = reference.states
    pos = {s: i for i, s in enumerate(states)}
    origin = reference.zero_point_cm - np.sum(reference.frequencies_cm) / 2
    blocks = []
    initial = []
    maximum_energy_change = 0.0
    started = perf_counter()
    for old in reference.blocks:
        indices = np.asarray(old["indices"])
        h = np.asarray(old["hamiltonian_cm"])
        graph = h != 0
        np.fill_diagonal(graph, False)
        count, labels = connected_components(graph, directed=False)
        for component in range(count):
            local = np.flatnonzero(labels == component)
            ix = indices[local]
            members = [t for t in targets if pos[t] in ix]
            if not members:
                continue
            hh = h[np.ix_(local, local)]
            energies, vectors = eigh(hh, check_finite=False)
            columns = np.array(
                [
                    np.asarray(old["eigenvectors"])[
                        local, old["basis_to_root"][list(indices).index(pos[t])]
                    ]
                    for t in members
                ]
            ).T
            rr, cc = linear_sum_assignment(-(abs(columns.conj().T @ vectors) ** 2))
            assigned = {list(ix).index(pos[members[row]]): int(col) for row, col in zip(rr, cc)}
            remainder = [i for i in range(len(ix)) if i not in assigned]
            available = [i for i in range(len(ix)) if i not in assigned.values()]
            if remainder:
                rr, cc = linear_sum_assignment(-(abs(vectors[np.ix_(remainder, available)]) ** 2))
                assigned.update({remainder[row]: available[col] for row, col in zip(rr, cc)})
            roots = [assigned[i] for i in range(len(ix))]
            ss = tuple(states[i] for i in ix)
            blocks.append(
                dict(
                    indices=ix.tolist(),
                    hamiltonian_cm=hh,
                    eigenvalues_cm=energies - origin,
                    eigenvectors=vectors,
                    basis_to_root=roots,
                    direct_resonance_states=ix.tolist(),
                )
            )
            for target in members:
                row = list(ix).index(pos[target])
                root = roots[row]
                maximum_energy_change = max(
                    maximum_energy_change,
                    abs(energies[root] - origin - reference.energies_cm[pos[target]]),
                )
                initial.append(
                    dict(
                        target=target,
                        states=ss,
                        column=vectors[:, root],
                        energy_cm=float(energies[root]),
                    )
                )
    if maximum_energy_change > 1e-7:
        raise ValueError("exact graph decomposition changed target energies")
    reference = replace(reference, blocks=tuple(blocks))
    (out / "connected_native_reference.json").write_text(
        json.dumps(asdict(reference), default=_encode) + "\n"
    )
    combinations = []
    for row in req["observations"]:
        weights = np.zeros(len(targets))
        for s, w in zip(row["states"], row["coefficients"]):
            weights[targets.index(mapped(s))] += w
        combinations.append(weights)
    print(
        "reusing native matrices; active products",
        sum(len(b["indices"]) for b in blocks),
        "of",
        len(states),
        "components",
        [len(b["indices"]) for b in blocks],
        "energy change",
        maximum_energy_change,
        flush=True,
    )
    fitted, qualification = refine_sonic_gvpt2_polyads(
        field,
        reference,
        target_states=targets,
        initial_tracked_states=initial,
        require_convergence=False,
        return_state=True,
        allow_reduced_quartic_model=True,
        maximum_mode_quanta=6,
        maximum_quanta=6,
        maximum_states=512,
        maximum_iterations=12,
        batch_size=2,
        energy_tolerance_cm=0.01,
        wavefunction_tolerance=0.01,
        external_amplitude_tolerance=0.1,
        energy_combinations=combinations,
        checkpoint_path=out / "connected_closure_checkpoint.json",
    )
    fp = {s: i for i, s in enumerate(fitted.states)}
    pred = np.array(combinations) @ np.array([fitted.energies_cm[fp[t]] for t in targets])
    before = np.array([o["predicted_cm"] for o in summary["selected"]["observations"]])
    rows = [
        dict(
            row,
            predicted_cm=float(p),
            residual_cm=float(p - row["value_cm"]),
            support_change_cm=float(p - old),
        )
        for row, p, old in zip(req["observations"], pred, before)
    ]
    report = dict(
        converged=qualification["converged"],
        reason=qualification["reason"],
        history=qualification["history"],
        native_checks=checks,
        graph_decomposition_target_energy_change_cm=maximum_energy_change,
        observations=rows,
        maximum_support_change_cm=float(np.max(abs(pred - before))),
        rmse_cm=float(np.sqrt(np.mean([o["residual_cm"] ** 2 for o in rows]))),
        seconds=perf_counter() - started,
    )
    (out / "comparison.json").write_text(json.dumps(report, indent=2, default=_encode) + "\n")
    (out / "native_reference.json").write_text(json.dumps(asdict(fitted), default=_encode) + "\n")
    print(
        json.dumps({k: v for k, v in report.items() if k != "history"}, default=_encode), flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-directory", type=Path, required=True)
    args = parser.parse_args()
    refine_fit(args.fit_directory)


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        main()
