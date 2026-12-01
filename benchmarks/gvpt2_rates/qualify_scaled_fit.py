"""Independently qualify an exported scaled field and its selected root assignment."""

import argparse
import hashlib
from dataclasses import asdict
import json
import pickle
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE / "packages").glob("*/src"))]
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, SonicGVPT2Result, _modalize_sonic_field
from matrix_trinity.targeted_polyads import (
    CanonicalGVPT2Workspace,
    _encode,
    _decode,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-directory", type=Path, required=True)
    args = parser.parse_args()
    base = args.fit_directory
    out = base / "qualification"
    out.mkdir(exist_ok=True)
    summary = json.loads((base / "fit_summary.json").read_text())
    req = summary["request"]
    seed = json.loads((base / "assignment_seed.json").read_text())
    arrays = np.load(base / "dual_level_field.npz")
    field = SonicVPT2Input(
        *(arrays[k] for k in ("f2", "f3", "f4", "g0", "g1", "g2")),
        float(arrays["pseudopotential_cm"]),
        quartic_coverage="semidiagonal",
        symmetry_actions=tuple(arrays["symmetry_actions"]),
    )
    ev = pickle.loads(Path(req["compiled_evaluator"]).read_bytes())
    theta = np.array(summary["selected"]["log_frequency_scales"])
    hfast, _ = ev.matrix(theta)
    freq, newm, *_ = _modalize_sonic_field(field)
    overlap = np.linalg.inv(ev.modes) @ newm
    mapping = np.asarray(seed["mode_map_base_to_fitted_zero_based"])
    signs = np.sign(overlap[np.arange(ev.n), mapping])
    phases = np.prod(signs[None, :] ** ev.occupations, axis=1)

    def mapped(state):
        a = np.zeros(ev.n, int)
        a[mapping] = state
        return tuple(map(int, a))

    states = tuple(mapped(s) for s in ev.states)
    pos = {s: i for i, s in enumerate(states)}
    previous = json.loads(Path(req["reference"]).read_text(), object_hook=_decode)
    profile = previous["diagnostics"]["effective_operator_profile"]
    workspace = CanonicalGVPT2Workspace(
        field, operator_options=profile, allow_reduced_quartic_model=True
    )
    chars = np.array([np.sign(np.diag(a)) for a in ev.modal_actions])
    labels = np.prod(chars[None, :, :] ** ev.occupations[:, None, :], axis=2)
    sectors = [np.flatnonzero(np.all(labels == s, axis=1)) for s in np.unique(labels, axis=0)]
    targets = [mapped(t["target"]) for t in seed["targets"]]
    initial = []
    blocks = []
    energies = np.zeros(len(states))
    diagonal = np.zeros(len(states))
    maxerror = 0.0
    started = perf_counter()
    for ix in sectors:
        ss = tuple(states[i] for i in ix)
        h = workspace.matrix(ss)
        expected = phases[ix, None] * hfast[np.ix_(ix, ix)] * phases[None, ix]
        maxerror = max(maxerror, float(np.max(abs(h - expected))))
        values, vectors = eigh(h, check_finite=False)
        members = [(j, t) for j, t in enumerate(seed["targets"]) if pos[targets[j]] in ix]
        target_columns = (
            np.array([phases[ix] * np.array(t["column"])[ix] for _, t in members]).T
            if members
            else np.zeros((len(ix), 0))
        )
        assigned = {}
        if members:
            rr, cc = linear_sum_assignment(-(abs(target_columns.T @ vectors) ** 2))
            assigned = {
                list(ix).index(pos[targets[members[row][0]]]): int(col) for row, col in zip(rr, cc)
            }
        remainder = [i for i in range(len(ix)) if i not in assigned]
        available = [i for i in range(len(ix)) if i not in assigned.values()]
        if remainder:
            rr, cc = linear_sum_assignment(-(abs(vectors[np.ix_(remainder, available)]) ** 2))
            assigned.update({remainder[row]: available[col] for row, col in zip(rr, cc)})
        roots = [assigned[i] for i in range(len(ix))]
        energies[ix] = values[roots]
        diagonal[ix] = np.diag(h).real
        blocks.append(
            dict(
                indices=ix.tolist(),
                hamiltonian_cm=h,
                eigenvalues_cm=values,
                eigenvectors=vectors,
                basis_to_root=roots,
                direct_resonance_states=ix.tolist(),
            )
        )
        for j, _ in members:
            row = list(ix).index(pos[targets[j]])
            root = roots[row]
            initial.append(
                dict(
                    target=targets[j],
                    states=ss,
                    column=vectors[:, root],
                    energy_cm=float(values[root]),
                )
            )
    if maxerror > 1e-7:
        raise ValueError(f"native field and fast evaluator differ: {maxerror}")
    origin = float(energies[pos[(0,) * ev.n]])
    relative = energies - origin
    fund = []
    for k in range(ev.n):
        s = [0] * ev.n
        s[k] = 1
        fund.append(relative[pos[tuple(s)]])
    for block in blocks:
        block["eigenvalues_cm"] = np.asarray(block["eigenvalues_cm"]) - origin
    reference = SonicGVPT2Result(
        freq,
        states,
        diagonal - origin,
        relative,
        np.array(fund),
        (),
        tuple(blocks),
        origin + float(np.sum(freq)) / 2,
        "Fitted native field on the common support with the conditional spectroscopic assignment.",
        diagnostics={"effective_operator_profile": profile},
    )
    combinations = []
    for row in req["observations"]:
        weights = np.zeros(len(targets))
        for s, w in zip(row["states"], row["coefficients"]):
            weights[targets.index(mapped(s))] += w
        combinations.append(weights)
    exact_pred = np.array(combinations) @ np.array([relative[pos[t]] for t in targets])
    fit_pred = np.array([o["predicted_cm"] for o in summary["selected"]["observations"]])
    checks = dict(
        maximum_native_matrix_difference_cm=maxerror,
        maximum_prediction_difference_cm=float(np.max(abs(exact_pred - fit_pred))),
        seconds=perf_counter() - started,
        field_sha256=hashlib.sha256((base / "dual_level_field.npz").read_bytes()).hexdigest(),
    )
    (out / "native_field_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    (out / "initial_native_reference.json").write_text(
        json.dumps(asdict(reference), default=_encode) + "\n"
    )
    print("native field verified", checks, flush=True)
    from refine_cached_fit import refine_fit

    refine_fit(base)


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        main()
