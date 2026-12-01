"""State-averaged LAM/SAM contraction on the saved glycine Galerkin model."""

import bootstrap  # noqa: F401
import json
from itertools import product
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from matrix_pdvci import (
    load_mode_archive,
    ProductOperator,
    ProductTerm,
    ModalMCSCFSettings,
    state_averaged_mcscf,
    DressedSelectionSettings,
    solve_dressed_selected_vci,
    second_order_effective_property,
)
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR

HERE = Path(__file__).resolve().parent


def load():
    folder = HERE / "glycine_contracted"
    modes = tuple(load_mode_archive(folder / f"mode_{i}.npz") for i in range(2))
    entries = json.loads((folder / "operators.json").read_text())

    def construct(rows):
        return ProductOperator(
            modes,
            tuple(
                ProductTerm(
                    complex(*row["coefficient"]),
                    tuple((int(i), name) for i, name in row["factors"]),
                )
                for row in rows
            ),
        )

    return construct(entries["hamiltonian"]), tuple(construct(p) for p in entries["properties"])


def strength(vectors, properties):
    return sum(abs(vectors.conj().T @ p @ vectors) ** 2 for p in properties)


def ir_errors(reference_energies, reference_strengths, candidate_energies, candidate_strengths):
    reference = (
        IR_TRANSITION_FACTOR
        * (reference_energies[1:] - reference_energies[0])
        * reference_strengths[0, 1:]
    )
    candidate = (
        IR_TRANSITION_FACTOR
        * (candidate_energies[1:] - candidate_energies[0])
        * candidate_strengths[0, 1:]
    )
    strong = reference > 1.0
    relative = abs(candidate[strong] - reference[strong]) / reference[strong]
    return float(np.max(relative, initial=0.0)), float(np.max(abs(candidate - reference)))


def report():
    h, properties = load()
    states = tuple(product(*(range(m.dimension) for m in h.modes)))
    full = h.sparse_matrix(states).toarray()
    fp = [p.sparse_matrix(states).toarray() for p in properties]
    ef, vf = eigh(full, subset_by_index=(0, 7))
    sf = strength(vf, fp)
    rows = []
    for dims in ((16, 4), (24, 5), (24, 6), (28, 5), (28, 6), (32, 6)):
        ids = np.array(
            [i * h.modes[1].dimension + j for i, j in product(range(dims[0]), range(dims[1]))]
        )
        baseline = full[np.ix_(ids, ids)]
        bprops = [p[np.ix_(ids, ids)] for p in fp]
        eb, vb = eigh(baseline, subset_by_index=(0, 7))
        sb = strength(vb, bprops)
        t = perf_counter()
        result = state_averaged_mcscf(
            h,
            dims,
            target_root_indices=tuple(range(8)),
            properties=properties,
            settings=ModalMCSCFSettings(maximum_iterations=500, gradient_tolerance_cm=1e-6),
        )
        elapsed = perf_counter() - t
        contracted_states = tuple(product(*(range(d) for d in dims)))
        hm = result.hamiltonian.sparse_matrix(contracted_states).toarray()
        pm = [p.sparse_matrix(contracted_states).toarray() for p in result.properties]
        e, v = eigh(hm, subset_by_index=(0, 7))
        s = strength(v, pm)
        r = solve_dressed_selected_vci(
            result.hamiltonian,
            contracted_states,
            tuple(
                contracted_states[i] for i in np.argsort(np.real(np.diag(hm)))[: min(12, len(hm))]
            ),
            settings=DressedSelectionSettings(
                roots=8,
                maximum_iterations=80,
                promotion_batch=8,
                energy_score_threshold_cm=0.003,
                wavefunction_weight_threshold=1e-6,
                property_strength_threshold=3e-8,
                workers=1,
            ),
            selection_properties=result.properties,
        )
        vr = r.variational_eigenvectors
        sr = sum(
            abs(vr.conj().T @ second_order_effective_property(p, r.wave_operator) @ vr) ** 2
            for p in pm
        )
        row = dict(
            dimensions=dims,
            modal_iterations=len(result.history),
            modal_objective_evaluations=result.objective_evaluations,
            modal_converged=result.converged,
            modal_seconds=elapsed,
            initial_weighted_energy_cm=float(np.mean(eb)),
            optimized_weighted_energy_cm=float(np.mean(e)),
            max_initial_gap_error_cm=float(np.max(abs((eb - eb[0]) - (ef - ef[0])))),
            max_optimized_gap_error_cm=float(np.max(abs((e - e[0]) - (ef - ef[0])))),
            max_initial_strength_error_au=float(np.max(abs(sb - sf))),
            max_optimized_strength_error_au=float(np.max(abs(s - sf))),
            max_initial_significant_ir_relative_error=ir_errors(ef, sf, eb, sb)[0],
            max_optimized_significant_ir_relative_error=ir_errors(ef, sf, e, s)[0],
            selected=len(r.variational_indices),
            pdvci_converged=r.converged,
            max_selected_gap_error_cm=float(
                np.max(abs((r.energies_cm - r.energies_cm[0]) - (e - e[0])))
            ),
            max_selected_strength_error_au=float(np.max(abs(sr - s))),
            first_gap_full_cm=float(ef[1] - ef[0]),
            first_gap_initial_cm=float(eb[1] - eb[0]),
            first_gap_optimized_cm=float(e[1] - e[0]),
            final_gradient_norm_cm=result.history[-1].gradient_norm_cm,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
        (HERE / "glycine_mcscf.json").write_text(
            json.dumps(
                dict(
                    source="saved TRINITY glycine one-torsion/one-bath Galerkin Hamiltonian",
                    new_qm_points=0,
                    full_dimension=len(states),
                    targets="eight lowest CI roots, equal state weights",
                    full_first_gap_cm=float(ef[1] - ef[0]),
                    results=rows,
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        report()
