"""Continue a scaled PES fit on its qualified support, preserving target branches."""

import argparse
import json
import pickle
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE / "packages").glob("*/src"))]
from matrix_trinity.scaled_field_fit import ScaledGVPT2Evaluator
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.targeted_polyads import _decode


def prepare(base, conditional_target_indices):
    base = Path(base)
    summary = json.loads((base / "fit_summary.json").read_text())
    request = summary["request"]
    qualification = json.loads((base / "qualification/comparison.json").read_text())
    if not qualification["converged"]:
        raise ValueError("support qualification must converge before continuation")
    reference = json.loads(
        (base / "qualification/native_reference.json").read_text(), object_hook=_decode
    )
    seed = json.loads((base / "assignment_seed.json").read_text())
    old = pickle.loads(Path(request["compiled_evaluator"]).read_bytes())
    theta = np.asarray(summary["selected"]["log_frequency_scales"])
    mapping = np.asarray(seed["mode_map_base_to_fitted_zero_based"])
    _, new_modes, *_ = _modalize_sonic_field(old.native_field(theta))
    signs = np.sign((np.linalg.inv(old.modes) @ new_modes)[np.arange(old.n), mapping])
    native_states = [tuple(s) for s in reference["states"]]
    targets = sorted({tuple(s) for o in request["observations"] for s in o["states"]})
    target_native_indices = []
    for target in targets:
        mapped = np.zeros(old.n, int)
        mapped[mapping] = target
        target_native_indices.append(native_states.index(tuple(mapped)))
    used = sorted(
        {i for b in reference["blocks"] for i in b["indices"]} | set(target_native_indices)
    )
    states = sorted({tuple(np.asarray(native_states[i])[mapping]) for i in used})
    ev = ScaledGVPT2Evaluator(old.field, states)
    h, _ = ev.matrix(theta)
    lookup = {s: i for i, s in enumerate(states)}
    max_difference = 0.0
    for block in reference["blocks"]:
        ss = [tuple(np.asarray(native_states[i])[mapping]) for i in block["indices"]]
        ix = [lookup[s] for s in ss]
        phase = np.prod(signs ** np.asarray(ss), axis=1)
        native_h = np.asarray(block["hamiltonian_cm"]) * np.outer(phase, phase)
        max_difference = max(max_difference, float(np.max(abs(h[np.ix_(ix, ix)] - native_h))))
    if max_difference > 1e-7:
        raise ValueError(f"expanded evaluator disagrees with native matrices: {max_difference}")
    chars = np.asarray([np.sign(np.diag(a)) for a in ev.modal_actions])
    if not ev.modal_actions or any(
        np.max(abs(a - np.diag(np.diag(a)))) > ev.field.symmetry_tolerance for a in ev.modal_actions
    ):
        raise ValueError("conditional continuation requires diagonal molecular characters")
    signatures = np.prod(chars[None, :, :] ** ev.occupations[:, None, :], axis=2)
    sectors = [
        np.flatnonzero(np.all(signatures == s, axis=1)) for s in np.unique(signatures, axis=0)
    ]
    columns = np.zeros((len(states), len(targets)), complex)
    for j, target in enumerate(targets):
        mapped = np.zeros(ev.n, int)
        mapped[mapping] = target
        native_position = native_states.index(tuple(mapped))
        block = next((b for b in reference["blocks"] if native_position in b["indices"]), None)
        if block is None:
            columns[lookup[target], j] = 1
            continue
        root = block["basis_to_root"][block["indices"].index(native_position)]
        ss = [tuple(np.asarray(native_states[i])[mapping]) for i in block["indices"]]
        phase = np.prod(signs ** np.asarray(ss), axis=1)
        columns[[lookup[s] for s in ss], j] = np.asarray(block["eigenvectors"])[:, root] * phase
    fixed = {}
    overlaps = []
    for ix in sectors:
        local = [j for j, t in enumerate(targets) if lookup[t] in ix]
        if not local:
            continue
        _, vectors = eigh(h[np.ix_(ix, ix)], check_finite=False)
        weights = abs(columns[np.ix_(ix, local)].conj().T @ vectors) ** 2
        rr, cc = linear_sum_assignment(-weights)
        for row, col in zip(rr, cc):
            fixed[str(local[row])] = int(col)
            overlaps.append(float(weights[row, col]))
    if min(overlaps) < 1 - 1e-8:
        raise ValueError("qualified target branch transport lost overlap")
    fixed = {str(j): fixed[str(j)] for j in conditional_target_indices}
    out = base / "final_refit"
    out.mkdir(exist_ok=True)
    cache = out / "compiled_evaluator.pickle"
    cache.write_bytes(pickle.dumps(ev, protocol=5))
    request.update(
        output=str(out),
        compiled_evaluator=str(cache),
        initial_log_frequency_scales=theta.tolist(),
        fixed_target_ranks=fixed,
    )
    (out / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    checks = dict(
        maximum_native_matrix_difference_cm=max_difference,
        minimum_target_overlap=min(overlaps),
        states=len(states),
        previous_fit=str(base),
        qualification=str(base / "qualification/comparison.json"),
    )
    (out / "continuation_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-directory", type=Path, required=True)
    parser.add_argument(
        "--conditional-target-index",
        type=int,
        action="append",
        required=True,
        help="zero-based target index whose mixed assignment is conditioned",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=2, user_api="blas"):
        prepare(args.fit_directory, args.conditional_target_index)
