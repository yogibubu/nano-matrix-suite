"""Compare imidazole microsolvation geometries and add ORACLE-CM5 CPCM."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[3]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_chem import (  # noqa: E402
    prepare_hydrogen_bond_recognition,
    read_xyz_atoms_coords,
)
from matrix_chem.topology.elements import atomic_number  # noqa: E402
from matrix_oracle import (  # noqa: E402
    HydrogenBondChargeContact,
    WaterHydrogenBondResponseParameters,
    evaluate_hydrogen_bond_charge_response,
    evaluate_water_hydrogen_bond_charge_response,
)
from matrix_pyscf.population import population_observables_from_pyscf  # noqa: E402
from matrix_seraph import resident_solvent_template  # noqa: E402
from matrix_zaff import ellipsoidal_repulsive_site_boundary  # noqa: E402
from matrix_zaff.cpcm import CPCMConfinement, CPCMReactionField  # noqa: E402

import run_sentinel_ga as benchmark  # noqa: E402


HERE = Path(__file__).resolve().parent
ANGSTROM_TO_BOHR = 1.8897261254578281
HARTREE_TO_KCAL_MOL = 627.5094740631
SOLUTE_ATOMS = 9
WATERS = 3
METHODS = {
    "SOLVATOR QUICKDOCK": (
        HERE
        / "alpb_wall_refinement"
        / "imidazole_3w_solvator_quickdock_gfn2_alpb_wall.xyz"
    ),
    "SENTINEL GA network": (
        HERE
        / "alpb_wall_refinement"
        / "imidazole_3w_sentinel_ga_candidate02_gfn2_alpb_wall.xyz"
    ),
}


def _cm5(
    elements: tuple[str, ...],
    coordinates: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    from pyscf import dft, gto

    molecule = gto.M(
        atom=[
            (element, tuple(xyz))
            for element, xyz in zip(elements, coordinates, strict=True)
        ],
        basis="def2-tzvp",
        unit="Angstrom",
        charge=0,
        spin=0,
        verbose=0,
    )
    mean_field = dft.RKS(molecule)
    mean_field.xc = "pbe0"
    mean_field.grids.level = 3
    mean_field.conv_tol = 1.0e-10
    started = time.perf_counter()
    energy = float(mean_field.kernel())
    elapsed = time.perf_counter() - started
    if not mean_field.converged:
        raise RuntimeError("PBE0/def2-TZVP CM5 density did not converge")
    observables = population_observables_from_pyscf(
        molecule,
        mean_field.make_rdm1(),
        grid_level=4,
    )
    return np.asarray(observables.cm5_charges), energy, elapsed


def _align_to_reference(
    reference: np.ndarray,
    mobile: np.ndarray,
) -> tuple[np.ndarray, float]:
    reference_center = np.mean(reference[:SOLUTE_ATOMS], axis=0)
    mobile_center = np.mean(mobile[:SOLUTE_ATOMS], axis=0)
    left = mobile[:SOLUTE_ATOMS] - mobile_center
    right = reference[:SOLUTE_ATOMS] - reference_center
    u, _singular, vt = np.linalg.svd(left.T @ right)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    aligned = (mobile - mobile_center) @ rotation + reference_center
    solute_rmsd = float(
        np.sqrt(np.mean(np.sum((aligned[:SOLUTE_ATOMS] - reference[:SOLUTE_ATOMS]) ** 2, axis=1)))
    )
    return aligned, solute_rmsd


def _geometry_metrics(
    reference: np.ndarray,
    mobile: np.ndarray,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    aligned, solute_rmsd = _align_to_reference(reference, mobile)
    reference_waters = reference[SOLUTE_ATOMS:].reshape(WATERS, 3, 3)
    mobile_waters = aligned[SOLUTE_ATOMS:].reshape(WATERS, 3, 3)
    cost = np.linalg.norm(
        reference_waters[:, None, 0, :] - mobile_waters[None, :, 0, :],
        axis=2,
    )
    rows, columns = linear_sum_assignment(cost)
    order = columns[np.argsort(rows)]
    matched = mobile_waters[order]
    oxygen_displacements = np.linalg.norm(
        reference_waters[:, 0] - matched[:, 0],
        axis=1,
    )
    squared = []
    hydrogen_swaps = []
    for reference_water, mobile_water in zip(reference_waters, matched, strict=True):
        direct = np.sum((reference_water - mobile_water) ** 2)
        swapped_water = mobile_water[[0, 2, 1]]
        swapped = np.sum((reference_water - swapped_water) ** 2)
        use_swap = swapped < direct
        hydrogen_swaps.append(bool(use_swap))
        squared.extend(
            np.sum(
                (
                    reference_water
                    - (swapped_water if use_swap else mobile_water)
                )
                ** 2,
                axis=1,
            )
        )
    return (
        {
            "solute_rmsd_angstrom": solute_rmsd,
            "oxygen_rmsd_angstrom": float(
                np.sqrt(np.mean(oxygen_displacements**2))
            ),
            "oxygen_displacements_angstrom": oxygen_displacements.tolist(),
            "all_water_atom_rmsd_angstrom": float(np.sqrt(np.mean(squared))),
            "water_permutation_mobile_to_reference": order.tolist(),
            "hydrogen_swaps": hydrogen_swaps,
        },
        reference_waters,
        matched,
    )


def _bonds() -> tuple[tuple[int, int], ...]:
    imidazole = (
        (0, 3),
        (3, 2),
        (2, 1),
        (1, 8),
        (8, 0),
        (3, 4),
        (0, 5),
        (1, 6),
        (2, 7),
    )
    water = tuple(
        pair
        for molecule in range(WATERS)
        for pair in (
            (SOLUTE_ATOMS + 3 * molecule, SOLUTE_ATOMS + 3 * molecule + 1),
            (SOLUTE_ATOMS + 3 * molecule, SOLUTE_ATOMS + 3 * molecule + 2),
        )
    )
    return imidazole + water


def _class_calibrations() -> dict[tuple[str, str], dict[str, object]]:
    path = (
        ROOT
        / "packages/matrix-oracle/src/matrix_oracle/data"
        / "hbond_charge_response_l0.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        (str(item["donor_class"]), str(item["acceptor_class"])): item
        for item in payload["calibrations"]
    }


def _mapped_contact(
    donor: int,
    hydrogen: int,
    acceptor: int,
    *,
    water_by_atom: dict[int, tuple[int, int, int]],
    calibrations: dict[tuple[str, str], dict[str, object]],
) -> HydrogenBondChargeContact:
    donor_is_water = donor in water_by_atom
    acceptor_is_water = acceptor in water_by_atom
    key = ("OH", "N") if donor_is_water else ("NH", "O")
    calibration = calibrations[key]
    raw = calibration["contact"]
    donor_values = [float(item[1]) for item in raw["donor_polarization_response_e"]]
    donor_response = ((donor, donor_values[0]), (hydrogen, donor_values[1]))
    acceptor_values = [
        float(item[1]) for item in raw["acceptor_polarization_response_e"]
    ]
    if acceptor_is_water:
        oxygen, h1, h2 = water_by_atom[acceptor]
        acceptor_response = (
            (oxygen, acceptor_values[0]),
            (h1, acceptor_values[1]),
            (h2, acceptor_values[2]),
        )
    else:
        # The ORACLE class library transfers the N-acceptor displaced charge
        # into the local covalent environment. Pyridinic N8 has two ring
        # neighbours, so the compensating response is shared between them.
        compensation = -acceptor_values[0] / 2.0
        acceptor_response = (
            (acceptor, acceptor_values[0]),
            (0, compensation),
            (1, compensation),
        )
    return HydrogenBondChargeContact(
        donor=donor,
        hydrogen=hydrogen,
        acceptor=acceptor,
        donor_polarization_response_e=donor_response,
        acceptor_polarization_response_e=acceptor_response,
        charge_transfer_e=float(calibration["charge_transfer_e"]),
        label=f"{key[0]}...{key[1]}",
        reference_distance_angstrom=float(raw["reference_distance_angstrom"]),
        reference_mayer_bond_order=float(raw["reference_mayer_bond_order"]),
        vdw_radius_sum_angstrom=float(raw["vdw_radius_sum_angstrom"]),
    )


def _corrected_charges(
    elements: tuple[str, ...],
    coordinates: np.ndarray,
    solute_cm5: np.ndarray,
    water_cm5: np.ndarray,
) -> tuple[np.ndarray, dict[str, object]]:
    baseline = np.concatenate((solute_cm5, np.tile(water_cm5, WATERS)))
    numbers = tuple(int(atomic_number(element) or 0) for element in elements)
    waters = tuple(
        (
            SOLUTE_ATOMS + 3 * molecule,
            SOLUTE_ATOMS + 3 * molecule + 1,
            SOLUTE_ATOMS + 3 * molecule + 2,
        )
        for molecule in range(WATERS)
    )
    donors = ((3, 4),) + tuple(
        pair
        for oxygen, h1, h2 in waters
        for pair in ((oxygen, h1), (oxygen, h2))
    )
    acceptors = (8,) + tuple(water[0] for water in waters)
    plan = prepare_hydrogen_bond_recognition(
        numbers,
        _bonds(),
        donor_hydrogens=donors,
        acceptor_atoms=acceptors,
        selector_threshold=1.0e-8,
        minimum_angle_degrees=90.0,
    )
    pair_list = plan.new_pair_list(skin_angstrom=0.0)
    perceived = pair_list.perceive(coordinates)
    water_parameters = WaterHydrogenBondResponseParameters(
        isolated_cm5_e=tuple(map(float, water_cm5)),
    )
    water_response = evaluate_water_hydrogen_bond_charge_response(
        coordinates * ANGSTROM_TO_BOHR,
        waters,
        reference_charges_e=baseline,
        response_parameters=water_parameters,
        recognition=pair_list,
    )
    water_by_atom = {
        atom: water for water in waters for atom in water
    }
    calibrations = _class_calibrations()
    solute_water_contacts = tuple(
        _mapped_contact(
            contact.donor,
            contact.hydrogen,
            contact.acceptor,
            water_by_atom=water_by_atom,
            calibrations=calibrations,
        )
        for contact in perceived
        if not contact.intramolecular
        and ((contact.donor < SOLUTE_ATOMS) != (contact.acceptor < SOLUTE_ATOMS))
    )
    final_response = evaluate_hydrogen_bond_charge_response(
        coordinates * ANGSTROM_TO_BOHR,
        water_response.charges_e,
        solute_water_contacts,
    )
    correction = final_response.charges_e - baseline
    return final_response.charges_e, {
        "baseline_charge_sum_e": float(np.sum(baseline)),
        "corrected_charge_sum_e": float(np.sum(final_response.charges_e)),
        "maximum_abs_charge_correction_e": float(np.max(np.abs(correction))),
        "rms_charge_correction_e": float(np.sqrt(np.mean(correction**2))),
        "water_water_contact_strengths": water_response.contact_strengths.tolist(),
        "solute_water_contacts": [
            {
                "donor": item.donor,
                "hydrogen": item.hydrogen,
                "acceptor": item.acceptor,
                "label": item.label,
                "strength": float(strength),
            }
            for item, strength in zip(
                solute_water_contacts,
                final_response.contact_strengths,
                strict=True,
            )
        ],
        "charges_e": final_response.charges_e.tolist(),
    }


def _cpcm_record(
    path: Path,
    solute_cm5: np.ndarray,
    water_cm5: np.ndarray,
) -> dict[str, object]:
    elements, coordinates, _comment = read_xyz_atoms_coords(path)
    elements = tuple(elements)
    coordinates = np.asarray(coordinates, dtype=float)
    corrected, charge_record = _corrected_charges(
        elements,
        coordinates,
        solute_cm5,
        water_cm5,
    )
    baseline = np.concatenate((solute_cm5, np.tile(water_cm5, WATERS)))
    center = np.mean(coordinates[:SOLUTE_ATOMS], axis=0)
    axes = benchmark.ELLIPSOID_SEMIAXES_ANGSTROM["imidazole"]
    field = CPCMReactionField.compile(
        CPCMConfinement(
            center_bohr=center * ANGSTROM_TO_BOHR,
            semiaxes_bohr=axes * ANGSTROM_TO_BOHR,
            rotation=np.eye(3),
            dielectric=80.2,
            maximum_degree=6,
        )
    )
    wall = ellipsoidal_repulsive_site_boundary(
        center * ANGSTROM_TO_BOHR,
        axes * ANGSTROM_TO_BOHR,
        np.eye(3),
        elements,
    )
    coordinates_bohr = coordinates * ANGSTROM_TO_BOHR
    vacuum = benchmark._xtb_energy(elements, coordinates, model="gfn2")
    wall_energy = wall.evaluate(coordinates_bohr, elements).energy_hartree
    raw_cpcm = field.reaction_energy(coordinates_bohr, baseline)
    corrected_cpcm = field.reaction_energy(coordinates_bohr, corrected)
    return {
        "xyz": str(path.relative_to(HERE)),
        "gfn2_vacuum_hartree": float(vacuum),
        "zaff_wall_hartree": float(wall_energy),
        "cpcm_raw_cm5_hartree": float(raw_cpcm),
        "cpcm_hbond_corrected_cm5_hartree": float(corrected_cpcm),
        "cpcm_hbond_correction_kcal_per_mol": float(
            (corrected_cpcm - raw_cpcm) * HARTREE_TO_KCAL_MOL
        ),
        "total_vacuum_wall_corrected_cpcm_hartree": float(
            vacuum + wall_energy + corrected_cpcm
        ),
        "charge_response": charge_record,
    }


def _figure(reference_waters: np.ndarray, matched_waters: np.ndarray) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.2, 5.2))
    reference_o = reference_waters[:, 0]
    mobile_o = matched_waters[:, 0]
    for index, (left, right) in enumerate(
        zip(reference_o, mobile_o, strict=True),
        start=1,
    ):
        axis.plot(
            (left[0], right[0]),
            (left[1], right[1]),
            color="#777777",
            linewidth=1.0,
        )
        axis.text(left[0], left[1], f" {index}", fontsize=9)
    axis.scatter(
        reference_o[:, 0],
        reference_o[:, 1],
        color="#457b9d",
        s=70,
        label="SOLVATOR QUICKDOCK",
        zorder=3,
    )
    axis.scatter(
        mobile_o[:, 0],
        mobile_o[:, 1],
        color="#e76f51",
        marker="^",
        s=70,
        label="SENTINEL GA network",
        zorder=3,
    )
    axis.set_xlabel("solute-aligned x (Å)")
    axis.set_ylabel("solute-aligned y (Å)")
    axis.set_aspect("equal", adjustable="datalim")
    axis.legend(frameon=False)
    axis.set_title("Permutation-matched water oxygens")
    figure.tight_layout()
    path = HERE / "geometry_overlay_imidazole.png"
    figure.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(figure)
    return path


def main() -> None:
    solute_path = (
        ROOT
        / "packages/matrix-morpheus/src/matrix_morpheus/data/se_geometries/xyz"
        / "imidazole.xyz"
    )
    solute_elements, solute_coordinates, _comment = read_xyz_atoms_coords(solute_path)
    solvent = resident_solvent_template("water")
    solute_cm5, solute_energy, solute_seconds = _cm5(
        tuple(solute_elements),
        np.asarray(solute_coordinates),
    )
    water_cm5, water_energy, water_seconds = _cm5(
        tuple(solvent.elements),
        np.asarray(solvent.coordinates_angstrom),
    )
    geometries = {
        label: np.asarray(read_xyz_atoms_coords(path)[1], dtype=float)
        for label, path in METHODS.items()
    }
    geometry, reference_waters, matched_waters = _geometry_metrics(
        geometries["SOLVATOR QUICKDOCK"],
        geometries["SENTINEL GA network"],
    )
    records = {
        label: _cpcm_record(path, solute_cm5, water_cm5)
        for label, path in METHODS.items()
    }
    minimum = min(
        float(item["total_vacuum_wall_corrected_cpcm_hartree"])
        for item in records.values()
    )
    for item in records.values():
        item["relative_corrected_cpcm_kcal_per_mol"] = (
            float(item["total_vacuum_wall_corrected_cpcm_hartree"]) - minimum
        ) * HARTREE_TO_KCAL_MOL
    figure = _figure(reference_waters, matched_waters)
    result = {
        "schema": "matrix.seraph.geometry_cm5_cpcm_comparison.v1",
        "geometry_comparison": geometry,
        "cm5": {
            "level": "ORACLE L0 PBE0/def2-TZVP with APOC CM5",
            "imidazole_charges_e": solute_cm5.tolist(),
            "water_charges_e": water_cm5.tolist(),
            "imidazole_energy_hartree": solute_energy,
            "water_energy_hartree": water_energy,
            "calculation_wall_seconds": {
                "imidazole": solute_seconds,
                "water": water_seconds,
            },
        },
        "charge_response": {
            "water": "ORACLE continuous CM5-to-TIP3P-FB water response",
            "solute_water": (
                "ORACLE L0 paired-CM5 OH...N and NH...O class responses; "
                "fragment-neutral polarization plus charge transfer"
            ),
        },
        "cpcm": {
            "dielectric": 80.2,
            "maximum_degree": 6,
            "ellipsoid_semiaxes_angstrom": (
                benchmark.ELLIPSOID_SEMIAXES_ANGSTROM["imidazole"].tolist()
            ),
            "electronic_contract": (
                "GFN2-xTB vacuum plus ZAFF wall plus analytic ZAFF-CPCM; "
                "CPCM replaces ALPB and is not added to it"
            ),
            "records": records,
        },
        "figure": str(figure.relative_to(ROOT)),
    }
    path = HERE / "geometry_cm5_cpcm_results.json"
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(path)


if __name__ == "__main__":
    main()
