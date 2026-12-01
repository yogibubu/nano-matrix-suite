from __future__ import annotations

import numpy as np
import pytest

from matrix_fragment_ndo import (
    evaluate_oracle_linked_ct,
    evaluate_oracle_linked_fragment_ct,
    prepare_oracle_linked_fragment_reference,
)
from matrix_gfn2 import GFN2Calculator
from matrix_oracle import assemble_quasi_neutral_fragments, perceive_orbital_regions


def _ethane():
    cc = 1.54
    ch = 1.09
    coordinates = [(-cc / 2, 0.0, 0.0), (cc / 2, 0.0, 0.0)]
    for side, center_x in ((-1, -cc / 2), (1, cc / 2)):
        for angle in (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0):
            direction = np.asarray((
                -side / 3.0,
                2.0 * np.sqrt(2.0) / 3.0 * np.cos(angle),
                2.0 * np.sqrt(2.0) / 3.0 * np.sin(angle),
            ))
            coordinates.append(np.asarray((center_x, 0.0, 0.0)) + ch * direction)
    return ("C", "C") + ("H",) * 6, np.asarray(coordinates)


def _oracle_partition(symbols, coordinates):
    parent = GFN2Calculator(symbols)
    plan = perceive_orbital_regions(coordinates, parent._atomic_number_array)
    proposals = assemble_quasi_neutral_fragments(
        plan, parent._basis_template.spherical_atom,
        maximum_fragment_orbitals=8,
    )
    return plan, proposals


def test_oracle_ethane_link_atoms_pull_back_reference_and_ct_gradients():
    symbols, coordinates = _ethane()
    plan, proposals = _oracle_partition(symbols, coordinates)
    assert len(proposals) == 2
    assert all(len(proposal.boundary_bonds) == 1 for proposal in proposals)

    def evaluate(geometry):
        system = prepare_oracle_linked_fragment_reference(
            symbols,
            geometry,
            plan=plan,
            proposals=proposals,
            embedding_radius_angstrom=0.1,
        )
        ct = evaluate_oracle_linked_ct(
            system, range_bohr=4.0, ct_cutoff_bohr=100.0
        )
        return system, ct

    combined = evaluate_oracle_linked_fragment_ct(
        symbols,
        coordinates,
        plan=plan,
        proposals=proposals,
        embedding_radius_angstrom=0.1,
        range_bohr=4.0,
        ct_cutoff_bohr=100.0,
    )
    system, ct = combined.system, combined.ct
    assert len(system.synthetic_symbols) == 10  # two methane fragments, each capped once
    assert all(fragment.multiplicity == 1 for fragment in system.fragments)
    assert len(system.frames[0].link_bonds) == len(system.frames[1].link_bonds) == 1
    assert system.reference.localized_orbital_centers_bohr is not None
    assert ct.included_single_excitations > 0
    assert combined.energy_hartree == pytest.approx(
        system.reference.energy_hartree + ct.energy_hartree
    )
    np.testing.assert_allclose(
        combined.gradient_hartree_per_bohr,
        system.reference_gradient_hartree_per_bohr() + ct.gradient_hartree_per_bohr,
    )
    np.testing.assert_allclose(ct.gradient_hartree_per_bohr.sum(axis=0), 0.0, atol=2.0e-9)

    step = 1.0e-5
    plus, minus = coordinates.copy(), coordinates.copy()
    plus[0, 0] += step
    minus[0, 0] -= step
    system_plus, ct_plus = evaluate(plus)
    system_minus, ct_minus = evaluate(minus)
    bohr_per_angstrom = 1.8897261246257702
    reference_fd = (
        system_plus.reference.energy_hartree - system_minus.reference.energy_hartree
    ) / (2.0 * step * bohr_per_angstrom)
    ct_fd = (ct_plus.energy_hartree - ct_minus.energy_hartree) / (
        2.0 * step * bohr_per_angstrom
    )
    assert system.reference_gradient_hartree_per_bohr()[0, 0] == pytest.approx(
        reference_fd, abs=2.0e-7
    )
    assert ct.gradient_hartree_per_bohr[0, 0] == pytest.approx(ct_fd, abs=2.0e-7)
