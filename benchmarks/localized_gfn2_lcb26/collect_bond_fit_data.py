"""Collect GFN2 local two-level bond gaps and forces on LCB26 geometries."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_gfn2.hybrid_basis import build_hybrid_atomic_basis
from matrix_oracle import perceive_orbital_regions
from matrix_chem.topology.pipeline import build_topology_objects

from audit_targets import ROOT, build_report


INDEX = ROOT / "data/lcb26/enriched/index.json"
OUTPUT = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _formula_signature(symbols: list[str] | tuple[str, ...]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted(Counter(symbols).items()))


def _bond_class(symbol_a: str, symbol_b: str, order: float) -> str:
    category = 1 if order < 1.3 else 2 if order < 2.3 else 3
    return "".join(sorted((symbol_a, symbol_b))) + str(category)


def _case(
    identifier: str,
    split: str,
    symbols: list[str] | tuple[str, ...],
    coordinates_angstrom: np.ndarray,
    charge: int,
    multiplicity: int,
    source: Path,
    *,
    reference_hessian: np.ndarray | None = None,
) -> dict[str, object]:
    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    calculator = GFN2Calculator(
        symbols, charge=charge, multiplicity=multiplicity,
        temperature_kelvin=0.0, density_solver="diagonalization",
    )
    plan = perceive_orbital_regions(coordinates, calculator._atomic_number_array)
    _, _, _, synthons, _ = build_topology_objects(
        coordinates, calculator._atomic_number_array
    )
    atom_synthons = [
        {
            "charge": float(synthons.charge(index)),
            "covalency": float(synthons.covalency(index)),
            "delocalization": float(synthons.delocalization(index)),
            "strain": float(synthons.strain(index)),
            "sigma_index": float(synthons.sigma_index(index)),
            "pi_index": float(synthons.pi_index(index)),
            "pi_pi_index": float(synthons.pi_pi_index(index)),
        }
        for index in range(len(symbols))
    ]
    result = calculator.evaluate(
        coordinates, retain_orbitals=True,
        compute_bond_orders=False, collect_telemetry=False,
    )
    if not result.converged or result.orbital_state is None:
        raise RuntimeError(f"GFN2 did not converge on {identifier}")
    model = calculator._model(coordinates * ANGSTROM_TO_BOHR, relocate_basis=True)
    basis, overlap, _, _, _, partition = model[:6]
    hybrid = build_hybrid_atomic_basis(
        coordinates,
        np.asarray(basis.spherical_atom), basis.spherical_shell,
        partition.orbital_shell, partition.reference_population,
        overlap, tuple(plan.bonds),
    )
    fock = hybrid.transform_operator(result.orbital_state.fock)
    metric = hybrid.transform_operator(result.orbital_state.overlap)
    orders = {(min(a, b), max(a, b)): float(order)
              for a, b, order in plan.pauling_bond_orders}
    bonds = []
    unresolved_bonds = []
    for left, right in plan.bonds:
        if (right not in hybrid.bond_columns_by_atom[left]
                or left not in hybrid.bond_columns_by_atom[right]):
            unresolved_bonds.append([int(left), int(right)])
            continue
        left_index = int(hybrid.atom_orbitals[left][
            hybrid.bond_columns_by_atom[left][right]
        ])
        right_index = int(hybrid.atom_orbitals[right][
            hybrid.bond_columns_by_atom[right][left]
        ])
        indices = (left_index, right_index)
        eigenvalues, eigenvectors = eigh(
            fock[np.ix_(indices, indices)],
            metric[np.ix_(indices, indices)],
        )
        local_metric = metric[np.ix_(indices, indices)]
        metric_eigenvalues, metric_eigenvectors = eigh(local_metric)
        if np.min(metric_eigenvalues) <= 0.0:
            raise RuntimeError(f"nonpositive local bond metric on {identifier}: {left},{right}")
        metric_sqrt = (
            metric_eigenvectors * np.sqrt(metric_eigenvalues)
        ) @ metric_eigenvectors.T
        bonding_lowdin = metric_sqrt @ eigenvectors[:, 0]
        bonding_weights = np.square(bonding_lowdin)
        bonding_weights /= np.sum(bonding_weights)
        gap = float(eigenvalues[1] - eigenvalues[0])
        if not np.isfinite(gap) or gap <= 0.0:
            raise RuntimeError(f"invalid local bond gap on {identifier}: {left},{right}")
        order = orders[(min(left, right), max(left, right))]
        distance = float(np.linalg.norm(coordinates[left] - coordinates[right]) * ANGSTROM_TO_BOHR)
        bonds.append({
            "atoms_zero_based": [left, right],
            "class": _bond_class(symbols[left], symbols[right], order),
            "pauling_order": order,
            "distance_bohr": distance,
            "local_gap_hartree": gap,
            "bonding_lowdin_weights": bonding_weights.tolist(),
            "bonding_coefficient_weight_difference": float(abs(
                bonding_weights[0] - bonding_weights[1]
            )),
        })
    case = {
        "id": identifier,
        "split": split,
        "source": str(source.relative_to(ROOT)),
        "source_sha256": _sha256(source),
        "symbols": tuple(symbols),
        "charge": charge,
        "multiplicity": multiplicity,
        "coordinates_angstrom": coordinates.tolist(),
        "atomic_synthons": atom_synthons,
        "gfn2_energy_hartree": float(result.energy_hartree),
        "gfn2_gradient_hartree_per_bohr": np.asarray(
            result.gradient_hartree_per_bohr, dtype=float
        ).tolist(),
        "gfn2_iterations": int(result.iterations),
        "bonds": bonds,
        "unresolved_bonds_zero_based": unresolved_bonds,
    }
    if reference_hessian is not None:
        hessian = calculator.ground_state_hessian(
            result.orbital_state
        ).hessian_hartree_per_bohr2
        case["gfn2_hessian_hartree_per_bohr2"] = np.asarray(hessian).tolist()
        case["reference_hessian_hartree_per_bohr2"] = np.asarray(reference_hessian).tolist()
    return case


def main() -> None:
    audit = build_report()
    harmonic = []
    withheld_formulas = set()
    excluded_harmonic = []
    for item in audit["cases"]:
        record_path = ROOT / item["harmonic_record"]
        record = json.loads(record_path.read_text())
        if set(record["atoms"]) - {"H", "C", "N", "O"}:
            excluded_harmonic.append(item["id"])
            continue
        if item["split"] != "train":
            withheld_formulas.add(_formula_signature(record["atoms"]))
        harmonic.append((item, record_path, record))

    index = json.loads(INDEX.read_text())
    cases = []
    excluded_formula_count = 0
    for row in index["records"]:
        if (set(row["elements"]) - {"H", "C", "N", "O"}
                or row["charge"] != 0 or row["multiplicity"] != 1):
            continue
        if tuple(sorted(row["element_counts"].items())) in withheld_formulas:
            excluded_formula_count += 1
            continue
        record_path = ROOT / "data/lcb26" / row["record_path"]
        record = json.loads(record_path.read_text())
        if _formula_signature(record["atoms"]) != tuple(sorted(row["element_counts"].items())):
            raise RuntimeError(f"LCB26 indexed composition mismatch: {row['identifier']}")
        cases.append(_case(
            f"LCB26:index:{row['dataset']}:{row['identifier']}",
            "train_geometry", record["atoms"],
            np.asarray(record["coordinates_angstrom"], dtype=float),
            row["charge"], row["multiplicity"], record_path,
        ))
        if len(cases) % 25 == 0:
            print(f"indexed geometry {len(cases)}", flush=True)
    indexed_count = len(cases)
    for item, record_path, record in harmonic:
        cases.append(_case(
            f"LCB26:harmonic:{item['id']}", item["split"], record["atoms"],
            np.asarray(record["mp2_optimized_coordinates_angstrom_in_lcb26_frame"], dtype=float),
            item["charge"], item["multiplicity"], record_path,
            reference_hessian=np.asarray(record["cartesian_hessian"]["values"], dtype=float),
        ))
        print(f"harmonic {item['id']}", flush=True)
    output = {
        "schema": "matrix.localized_gfn2_lcb26_bond_fit_data.v1",
        "index": str(INDEX.relative_to(ROOT)),
        "index_sha256": _sha256(INDEX),
        "harmonic_campaign_sha256": audit["source_campaign_sha256"],
        "selection": "indexed neutral singlets containing only H,C,N,O; all formulas of harmonic validation and external cases withheld",
        "indexed_training_count": indexed_count,
        "indexed_withheld_formula_count": excluded_formula_count,
        "harmonic_split_counts": audit["split_counts"],
        "included_harmonic_split_counts": dict(Counter(
            item["split"] for item, _, _ in harmonic
        )),
        "excluded_harmonic_non_hcon": excluded_harmonic,
        "gap_definition": "difference of the two generalized Fock/overlap eigenvalues in each directed-hybrid GFN2 bond block",
        "bonding_polarization_definition": "absolute difference of squared Lowdin-orthogonalized coefficients of the lower generalized bond-block eigenvector",
        "atomic_synthon_definition": "ORACLE geometry-only atomic charge, covalency, delocalization, strain, sigma, pi, and pi-pi indices at the stored geometry",
        "cases": cases,
    }
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {OUTPUT} with {len(cases)} cases", flush=True)


if __name__ == "__main__":
    main()
