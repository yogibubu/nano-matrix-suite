"""Termwise parity against an instrumented xTB 6.7.1/libxtb oracle.

The fixture is the water geometry in ``validation/gfnff_term_parity``.  The
reference values were emitted after each native GFN-FF kernel, with the
topology held fixed, by xTB commit f7b16e3 (GFN-FF 1.0.3).  Keeping energies,
gradients, topology charges, EEQ charges and resolved pair parameters here
prevents a cancellation in the total energy from masquerading as parity.
"""

from __future__ import annotations

import numpy as np
import pytest

from matrix_engines import DerivativeOrder, PotentialSystem
from matrix_architect import (
    GfnffPreparedBondLayer,
    GfnffPreparedCoordinationLayer,
    GfnffPreparedD3Layer,
    GfnffPreparedEEQLayer,
    GfnffPreparedNCILayer,
    GfnffPreparedRepulsionLayer,
    GfnffPreparedValenceLayer,
    ZaffForceField,
    assert_complete_gfnff_model,
    compile_gfnff_migration_model,
    save_force_field,
)
from matrix_zaff import (
    GFNFFD3Session,
    GFNFFEEQModel,
    GFNFFNCIModel,
    GFNFFRepulsionModel,
    GFNFFDynamicsRuntime,
    GFNFFSession,
    ZaffBackend,
)
from matrix_zaff.bonded import GFNFFDynamicGaussianBondModel
from matrix_zaff.gfnff_repulsion import GFNFFRepulsionSession
from matrix_zaff.gfnff_valence import GFNFFValenceModel


BOHR_TO_ANGSTROM = 0.52917721092
ENERGY_ATOL = 5.0e-15
GRADIENT_ATOL = 2.0e-13

XYZ_BOHR = np.asarray(
    (
        (0.0, 0.0, 0.0),
        (1.8088458464866857, 0.0, 0.0),
        (-0.4535100814145106, 1.7523373661821606, 0.0),
    )
)
ATOMIC_NUMBERS = np.asarray((8, 1, 1), dtype=np.intp)
COORDINATION = np.asarray((1.9165286187593371, 0.9747482480617351, 0.9746747344733060))
COVALENT_RADII_BOHR = np.asarray(
    (1.5873697974096619, 0.8062830717001458, 0.8062830717001458)
)
COORDINATION_PAIRS = np.asarray(((0, 1), (0, 2), (1, 2)), dtype=np.intp)

ORACLE = {
    "bond": (
        -0.270061619943197384,
        np.asarray(
            (
                (-0.025170817321660759, -0.032807548375913473, 0.0),
                (0.033661507654531520, -3.4694469519536142e-17, 0.0),
                (-0.008490690332870766, 0.032807548375913508, 0.0),
            )
        ),
    ),
    "angle": (
        0.000467637002153589395,
        np.asarray(
            (
                (0.006668905534452269, 0.008619432018700600, 0.0),
                (-0.000495832466019178, -0.006509278994042958, 0.0),
                (-0.006173073068433091, -0.002110153024657641, 0.0),
            )
        ),
    ),
    "repulsion": (
        0.0315583743499710800,
        np.asarray(
            (
                (0.06289394091665915, 0.08054424803262138, 0.0),
                (-0.08630934142873026, 0.001990868334699606, 0.0),
                (0.02341540051207110, -0.08253511636732098, 0.0),
            )
        ),
    ),
    "electrostatics": (
        -0.0890976904411059506,
        np.asarray(
            (
                (-0.03711077569022446, -0.04776836261733987, 0.0),
                (0.04004479819371333, 0.007303022725019401, 0.0),
                (-0.002934022503488872, 0.04046533989232046, 0.0),
            )
        ),
    ),
    "dispersion": (
        -0.000139318269992138628,
        np.asarray(
            (
                (6.830672415128887e-7, 8.998393857521200e-7, 0.0),
                (-7.547592828101822e-7, -1.248510841226659e-7, 0.0),
                (7.169204129702303e-8, -7.749883016295971e-7, 0.0),
            )
        ),
    ),
}

NPF2H4_XYZ_BOHR = np.asarray(
    (
        (1.5004028653063799, -2.8821914007003127, 0.0),
        (0.0, 1.9014216479777908, 0.0),
        (-0.0264958501099673, -5.0565140687145220, 0.0),
        (-1.3976282198402477, 4.6523621201146881, 0.0),
        (2.6220517012396587, -3.1431663591117403, 1.5395806674945165),
        (-1.4648986907206798, 0.7888548358394265, 1.9496493486165851),
        (2.6220517012396587, -3.1431663591117403, -1.5395806674945165),
        (-1.4648986907206798, 0.7888548358394265, -1.9496493486165851),
    )
)
NPF2H4_COVALENT_RADII_BOHR = np.asarray(
    (
        1.7889405653346984,
        2.7715980589692513,
        1.6125661434002916,
        1.6125661434002916,
        0.8062830717001458,
        0.8062830717001458,
        0.8062830717001458,
        0.8062830717001458,
    )
)
NPF2H4_TORSION_ORACLE = (
    4.72444543144222745e-5,
    np.asarray(
        (
            (7.96297276932506071e-5, -4.71043251133521079e-4, -4.26225494580294355e-5),
            (0.0, 0.0, 0.0),
            (-9.80221281437557157e-5, 1.20825973049933783e-4, -2.12134602705089706e-5),
            (0.0, 0.0, 0.0),
            (4.29691597832778781e-5, 1.84677902988542942e-4, -6.02179668896152438e-5),
            (0.0, 0.0, 0.0),
            (-2.45767593327706011e-5, 1.65539375095047825e-4, 1.24053976618153697e-4),
            (0.0, 0.0, 0.0),
        )
    ),
)
NPF2H4_TOPOLOGY_CHARGES = np.asarray(
    (
        -0.08223742349991937,
        0.19438773940692544,
        -0.19613951867908241,
        -0.28804110422747664,
        0.13918847108950128,
        0.04682668241027559,
        0.13918847108950105,
        0.046826682410275586,
    )
)
NPF2H4_RADII_BOHR = np.asarray((0.71, 1.09, 0.60, 0.60, 0.32, 0.32, 0.32, 0.32))
NPF2H4_HBOND_ORACLE = (
    -3.14261665789899956e-5,
    np.asarray(
        (
            (1.07970625527128994e-5, 1.49517233264534477e-5, 0.0),
            (-1.15754581831231662e-7, -1.53065556583731333e-7, -2.50513943135186247e-23),
            (8.70784078139952289e-6, -9.54848380672890240e-6, 0.0),
            (3.16784813944419319e-5, 4.61335419320307860e-6, -6.46234853557052871e-27),
            (1.96100840268043780e-7, -6.18876086994155777e-8, 1.12217090786782131e-7),
            (-2.57299159136304724e-5, -4.86987646947361491e-6, 5.29306289904565852e-5),
            (1.96100840268043780e-7, -6.18876086994155777e-8, -1.12217090786782131e-7),
            (-2.57299159136304724e-5, -4.86987646947361491e-6, -5.29306289904565852e-5),
        )
    ),
)
NPF2H4_XBOND_ORACLE = (
    -7.76698664473890379e-3,
    np.asarray(
        (
            (-7.88861963097615623e-4, -4.59012485750103991e-3, 0.0),
            (6.17083460822710241e-3, 7.12739908581640387e-3, 0.0),
            (-7.32303930278434267e-4, -4.23852127601018897e-4, 0.0),
            (-4.64966871485105078e-3, -2.11342210071434333e-3, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
    ),
)
ETHANE_XYZ_BOHR = np.asarray(
    (
        (0.0, 1.4391209302046963, 0.0),
        (0.0, -1.4391209302046963, 0.0),
        (-1.9188222377612216, 2.1838884520833566, 0.0),
        (0.9594120637436730, 2.1838846726311072, 1.6617495649462306),
        (0.9594120637436730, 2.1838846726311072, -1.6617495649462306),
        (1.9188222377612216, -2.1838884520833566, 0.0),
        (-0.9594120637436730, -2.1838846726311072, 1.6617495649462306),
        (-0.9594120637436730, -2.1838846726311072, -1.6617495649462306),
    )
)
ETHANE_BONDED_ATM_ORACLE = (
    -1.27637142718049609e-5,
    np.asarray(
        (
            (-2.34733293031113657e-11, -9.84910298630278791e-6, 2.75285707857647610e-21),
            (2.34733293070288930e-11, 9.84910298630278791e-6, 1.65953110393451177e-21),
            (-2.31484388945680034e-6, 8.89626814646769445e-6, 2.11758236813575085e-21),
            (1.15744013445839584e-6, 8.89627862540268849e-6, 2.00472931908353587e-6),
            (1.15744013445850426e-6, 8.89627862540268849e-6, -2.00472931908353587e-6),
            (2.31484388945680034e-6, -8.89626814646769445e-6, 5.29395592033937712e-22),
            (-1.15744013445850426e-6, -8.89627862540268849e-6, 2.00472931908353587e-6),
            (-1.15744013445850426e-6, -8.89627862540268849e-6, -2.00472931908353587e-6),
        )
    ),
)
TOLAN_XYZ_BOHR = np.asarray(
    (
        (2.716182, 1.227663, -0.171371),
        (4.109990, 1.261293, -0.093480),
        (4.815550, 0.118461, 0.282991),
        (4.129455, -1.058631, 0.581888),
        (2.735659, -1.093628, 0.504395),
        (2.027282, 0.049819, 0.127571),
        (0.599636, 0.014685, 0.048029),
        (-0.599622, -0.014808, -0.018747),
        (-2.027273, -0.049891, -0.098201),
        (-2.736628, 1.098107, -0.459011),
    )
) / BOHR_TO_ANGSTROM
TOLAN_SPECIAL_TORSION_ORACLE = (
    1.41306361723880783e-7,
    np.asarray(
        (
            (5.42740615748493749e-7, -2.50990370943273908e-6, -8.63840147768952073e-6),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (-7.29595992203166399e-7, 3.35434540480676179e-6, 1.16211279425872593e-5),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (7.28547518367636537e-7, -3.23533440785463014e-6, -1.16548588378076684e-5),
            (-5.41692141914698611e-7, 2.39089271248066164e-6, 8.67213237290987565e-6),
        )
    ),
)


def _assert_parity(family: str, energy: float, gradient: np.ndarray) -> None:
    reference_energy, reference_gradient = ORACLE[family]
    np.testing.assert_allclose(energy, reference_energy, atol=ENERGY_ATOL, rtol=0.0)
    np.testing.assert_allclose(
        np.asarray(gradient).reshape(3, 3),
        reference_gradient,
        atol=GRADIENT_ATOL,
        rtol=0.0,
    )


def test_libxtb_parity_gaussian_bond_with_dynamic_cn_reference() -> None:
    bonds = np.asarray(((0, 1), (0, 2)), dtype=np.intp)
    reference = np.asarray((1.6241642200262532, 1.6241529410609519))
    coefficients = np.asarray(((0.2603309031503853, 0.1534269451686646),) * 2)
    base = reference - np.sum(coefficients * COORDINATION[bonds], axis=1)
    model = GFNFFDynamicGaussianBondModel(
        coordination_pairs=COORDINATION_PAIRS,
        coordination_radii_angstrom=(
            COVALENT_RADII_BOHR[COORDINATION_PAIRS[:, 0]]
            + COVALENT_RADII_BOHR[COORDINATION_PAIRS[:, 1]]
        )
        * BOHR_TO_ANGSTROM,
        bonds=bonds,
        amplitudes_hartree=np.full(2, -0.138077009113788673),
        exponents_per_angstrom2=np.full(2, 0.649706251375999910)
        / BOHR_TO_ANGSTROM**2,
        reference_bases_angstrom=base * BOHR_TO_ANGSTROM,
        reference_cn_coefficients_angstrom=coefficients * BOHR_TO_ANGSTROM,
    )
    energy, gradient, _product, coordination = model.evaluate(
        XYZ_BOHR * BOHR_TO_ANGSTROM
    )
    np.testing.assert_allclose(coordination, COORDINATION, atol=2.0e-15, rtol=0.0)
    _assert_parity("bond", energy, gradient * BOHR_TO_ANGSTROM)


def test_libxtb_parity_angle() -> None:
    cutoff_squared = 0.595 * (COVALENT_RADII_BOHR[0] + COVALENT_RADII_BOHR[1]) ** 2
    model = GFNFFValenceModel(
        angle_atoms=np.asarray(((2, 0, 1),), dtype=np.intp),
        angle_parameters=np.asarray(
            ((1.74532925199432953, 0.292240402115107489, cutoff_squared, cutoff_squared),)
        ),
        torsion_atoms=np.empty((0, 4), dtype=np.intp),
        torsion_parameters=np.empty((0, 7)),
        special_torsion_atoms=np.empty((0, 4), dtype=np.intp),
        special_torsion_amplitudes_hartree=np.empty(0),
    )
    result = model.evaluate(XYZ_BOHR)
    _assert_parity("angle", result.energy_hartree, result.gradient_hartree_per_bohr)


def test_libxtb_parity_improper_double_minimum_torsion() -> None:
    atoms = np.asarray(((0, 6, 4, 2),), dtype=np.intp)
    cutoff_pairs = ((0, 6), (4, 6), (6, 2))
    cutoffs = np.asarray(
        [
            0.505
            * (
                NPF2H4_COVALENT_RADII_BOHR[left]
                + NPF2H4_COVALENT_RADII_BOHR[right]
            )
            ** 2
            for left, right in cutoff_pairs
        ]
    )
    model = GFNFFValenceModel(
        angle_atoms=np.empty((0, 3), dtype=np.intp),
        angle_parameters=np.empty((0, 4)),
        torsion_atoms=atoms,
        torsion_parameters=np.asarray(
            (
                (
                    -1.0,
                    1.0,
                    1.3962634015954636,
                    2.7874507866387543,
                    *cutoffs,
                ),
            )
        ),
        special_torsion_atoms=np.empty((0, 4), dtype=np.intp),
        special_torsion_amplitudes_hartree=np.empty(0),
    )
    result = model.evaluate(NPF2H4_XYZ_BOHR)
    reference_energy, reference_gradient = NPF2H4_TORSION_ORACLE
    np.testing.assert_allclose(
        result.energy_hartree, reference_energy, atol=ENERGY_ATOL, rtol=0.0
    )
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr.reshape(-1, 3),
        reference_gradient,
        atol=GRADIENT_ATOL,
        rtol=0.0,
    )


def test_corrected_libxtb_parity_special_acetylene_torsion() -> None:
    """Cover the intended xTB term after correcting its three index typos."""

    model = GFNFFValenceModel(
        angle_atoms=np.empty((0, 3), dtype=np.intp),
        angle_parameters=np.empty((0, 4)),
        torsion_atoms=np.empty((0, 4), dtype=np.intp),
        torsion_parameters=np.empty((0, 7)),
        special_torsion_atoms=np.asarray(((0, 5, 8, 9),), dtype=np.intp),
        special_torsion_amplitudes_hartree=np.asarray((3.75e-4,)),
    )
    result = model.evaluate(TOLAN_XYZ_BOHR)
    reference_energy, reference_gradient = TOLAN_SPECIAL_TORSION_ORACLE
    np.testing.assert_allclose(
        result.energy_hartree, reference_energy, atol=ENERGY_ATOL, rtol=0.0
    )
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr.reshape(-1, 3),
        reference_gradient,
        atol=GRADIENT_ATOL,
        rtol=0.0,
    )


def _npf2h4_hbond_model() -> GFNFFNCIModel:
    # Resolved xTB hblist1 and hblist2 records.  The values deliberately
    # include interactions damped almost to zero: parity covers list semantics,
    # not a hand-selected subset of energetically important contacts.
    terminal = (
        (2, 0, 4), (2, 0, 5), (2, 0, 6), (2, 0, 7),
        (2, 1, 4), (2, 1, 6),
        (3, 0, 5), (3, 0, 7),
        (3, 1, 4), (3, 1, 5), (3, 1, 6), (3, 1, 7),
        (3, 2, 4), (3, 2, 5), (3, 2, 6), (3, 2, 7),
    )
    oriented = (
        (0, 1, 4), (1, 0, 5), (0, 1, 6), (1, 0, 7),
        (1, 2, 5), (1, 2, 7), (0, 3, 4), (0, 3, 6),
    )
    neighbors = {
        0: (2, 4, 6),
        1: (3, 5, 7),
        2: (0,),
        3: (1,),
    }
    strengths = {
        0: (1.68, 1.60),
        1: (3.50, 1.50),
        2: (0.52, 1.50),
        3: (0.52, 1.50),
    }

    def charge_scale(charge: float, sign: float, shift: float = 1.0) -> float:
        exponential = np.exp(sign * 15.0 * charge)
        return float(exponential / (exponential + shift))

    atoms: list[tuple[int, ...]] = []
    parameters: list[np.ndarray] = []
    for acceptor, base, hydrogen in terminal:
        row = np.zeros(22)
        radab = NPF2H4_RADII_BOHR[acceptor] + NPF2H4_RADII_BOHR[base]
        qa = charge_scale(NPF2H4_TOPOLOGY_CHARGES[acceptor], -1.0)
        qb = charge_scale(NPF2H4_TOPOLOGY_CHARGES[base], -1.0)
        qh = charge_scale(NPF2H4_TOPOLOGY_CHARGES[hydrogen], 1.0)
        ca = strengths[acceptor]
        cb = strengths[base]
        row[[0, 1, 2, 3, 4, 5, 6]] = (1, qh, radab, 49, 85, 6, 22)
        row[7:11] = (qa * ca[0], qb * cb[0], ca[1], cb[1])
        row[15] = 1.0
        atoms.append((acceptor, base, hydrogen, -1, -1, -1, -1))
        parameters.append(row)

    for acceptor, base, hydrogen in oriented:
        base_neighbors = neighbors[base]
        row = np.zeros(22)
        radab = NPF2H4_RADII_BOHR[acceptor] + NPF2H4_RADII_BOHR[base]
        qa = charge_scale(NPF2H4_TOPOLOGY_CHARGES[acceptor], -1.0)
        qb = charge_scale(NPF2H4_TOPOLOGY_CHARGES[base], -1.0)
        qh = charge_scale(NPF2H4_TOPOLOGY_CHARGES[hydrogen], 1.0)
        ca = strengths[acceptor]
        cb = strengths[base]
        row[[0, 1, 2, 3, 4, 5, 6]] = (2, qh, radab, 49, 85, 6, 22)
        row[7] = ca[1] * qa * cb[0] * qb * 0.268
        row[11:14] = (1.8, -0.8, 11.2)
        row[14] = len(base_neighbors)
        row[15] = 1.0
        padded_neighbors = (*base_neighbors, *([-1] * (4 - len(base_neighbors))))
        atoms.append((acceptor, base, hydrogen, *padded_neighbors))
        parameters.append(row)

    return GFNFFNCIModel(
        hydrogen_bond_atoms=np.asarray(atoms, dtype=np.intp),
        hydrogen_bond_parameters=np.asarray(parameters),
        halogen_bond_atoms=np.empty((0, 3), dtype=np.intp),
        halogen_bond_parameters=np.empty((0, 7)),
        bonded_atm_atoms=np.empty((0, 3), dtype=np.intp),
        bonded_atm_amplitudes_hartree_bohr9=np.empty(0),
    )


def test_libxtb_parity_hydrogen_bonds() -> None:
    result = _npf2h4_hbond_model().evaluate(NPF2H4_XYZ_BOHR)
    reference_energy, reference_gradient = NPF2H4_HBOND_ORACLE
    np.testing.assert_allclose(
        result.energy_hartree, reference_energy, atol=ENERGY_ATOL, rtol=0.0
    )
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr.reshape(-1, 3),
        reference_gradient,
        atol=GRADIENT_ATOL,
        rtol=0.0,
    )


def test_libxtb_parity_halogen_bonds() -> None:
    contacts = np.asarray(
        ((3, 0, 1), (3, 2, 1), (5, 0, 1), (5, 2, 1), (7, 0, 1), (7, 2, 1)),
        dtype=np.intp,
    )
    parameters = []
    for acceptor, base, halogen in contacts:
        qx_exp = np.exp(15.0 * NPF2H4_TOPOLOGY_CHARGES[halogen])
        qb_exp = np.exp(-15.0 * NPF2H4_TOPOLOGY_CHARGES[base])
        constant = (qx_exp / (qx_exp + 0.03)) * (qb_exp / (qb_exp + 0.03))
        parameters.append(
            (
                constant,
                NPF2H4_RADII_BOHR[acceptor] + NPF2H4_RADII_BOHR[base],
                70.0,
                70.0,
                6.0,
                5.0,
                1.0,
            )
        )
    model = GFNFFNCIModel(
        hydrogen_bond_atoms=np.empty((0, 7), dtype=np.intp),
        hydrogen_bond_parameters=np.empty((0, 22)),
        halogen_bond_atoms=contacts,
        halogen_bond_parameters=np.asarray(parameters),
        bonded_atm_atoms=np.empty((0, 3), dtype=np.intp),
        bonded_atm_amplitudes_hartree_bohr9=np.empty(0),
    )
    result = model.evaluate(NPF2H4_XYZ_BOHR)
    reference_energy, reference_gradient = NPF2H4_XBOND_ORACLE
    np.testing.assert_allclose(
        result.energy_hartree, reference_energy, atol=ENERGY_ATOL, rtol=0.0
    )
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr.reshape(-1, 3),
        reference_gradient,
        atol=GRADIENT_ATOL,
        rtol=0.0,
    )


def test_libxtb_parity_bonded_atm() -> None:
    atoms = np.asarray(
        [
            (first - 1, second - 1, third - 1)
            for first in (6, 7, 8)
            for second in (3, 4, 5)
            for third in (1, 2)
        ],
        dtype=np.intp,
    )
    amplitudes = np.asarray(
        (
            -0.117079609875662849,
            -0.117079609875662766,
            -0.117079609875662904,
            -0.117079609875662821,
            -0.117079609875662960,
            -0.117079609875662849,
            -0.117079609875662904,
            -0.117079609875662821,
            -0.117079609875662960,
            -0.117079609875662849,
            -0.117079609875662988,
            -0.117079609875662904,
            -0.117079609875663029,
            -0.117079609875662960,
            -0.117079609875663071,
            -0.117079609875662974,
            -0.117079609875663099,
            -0.117079609875663029,
        )
    )
    model = GFNFFNCIModel(
        hydrogen_bond_atoms=np.empty((0, 7), dtype=np.intp),
        hydrogen_bond_parameters=np.empty((0, 22)),
        halogen_bond_atoms=np.empty((0, 3), dtype=np.intp),
        halogen_bond_parameters=np.empty((0, 7)),
        bonded_atm_atoms=atoms,
        bonded_atm_amplitudes_hartree_bohr9=amplitudes,
    )
    result = model.evaluate(ETHANE_XYZ_BOHR)
    reference_energy, reference_gradient = ETHANE_BONDED_ATM_ORACLE
    np.testing.assert_allclose(
        result.energy_hartree, reference_energy, atol=ENERGY_ATOL, rtol=0.0
    )
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr.reshape(-1, 3),
        reference_gradient,
        atol=GRADIENT_ATOL,
        rtol=0.0,
    )


def test_libxtb_parity_repulsion_including_bonded_branch() -> None:
    bonds = np.asarray(((0, 1), (0, 2)), dtype=np.intp)
    repz = np.asarray((6.0, 1.0, 1.0))
    repa = np.asarray((2.262269, 2.639785, 2.639785))
    repan = np.asarray((0.847242, 1.071395, 1.071395))
    nonbonded_scale = 0.4270
    hh_scale_override = 1.01152794383040523 / np.sqrt(repan[1] * repan[2])
    model = GFNFFRepulsionModel(
        bonded_pairs=bonds,
        bonded_amplitudes_hartree_bohr=(repz[bonds[:, 0]] * repz[bonds[:, 1]] * 1.7583),
        bonded_exponents_per_bohr3over2=np.sqrt(repa[bonds[:, 0]] * repa[bonds[:, 1]]),
        nonbonded_amplitude_factors=repz * np.sqrt(nonbonded_scale),
        nonbonded_exponent_factors=repan,
        nonbonded_class_codes=np.zeros(3, dtype=np.intp),
        scale_override_pairs=np.asarray(((1, 2),), dtype=np.intp),
        scale_override_values=np.asarray((hh_scale_override,)),
        nonbonded_cutoff_bohr=20.0,
    )
    result = GFNFFRepulsionSession(model).evaluate(XYZ_BOHR)
    _assert_parity("repulsion", result.energy_hartree, result.gradient_hartree_per_bohr)


def test_libxtb_parity_eeq_with_negative_atomic_gamma() -> None:
    model = GFNFFEEQModel(
        electronegativities_hartree=np.asarray((-1.721201, -1.227054, -1.227054)),
        cn_coefficients_hartree=np.asarray((0.157353, 0.008904, 0.008904)),
        gaussian_alpha_bohr2=np.asarray(
            (0.850943490631280941, 0.342305734761000069, 0.342305734761000069)
        ),
        hardness_hartree=np.asarray(
            (0.0543589172741336321, -0.471253311273102327, -0.471253311273102382)
        ),
        fragment_ids=np.zeros(3, dtype=np.intp),
        fragment_charges=np.asarray((0.0,)),
        coordination_pairs=COORDINATION_PAIRS,
        coordination_radii_bohr=(
            COVALENT_RADII_BOHR[COORDINATION_PAIRS[:, 0]]
            + COVALENT_RADII_BOHR[COORDINATION_PAIRS[:, 1]]
        ),
        tolerance=1.0e-14,
        maximum_iterations=1000,
        backend="direct",
    )
    result = model.evaluate(XYZ_BOHR)
    np.testing.assert_allclose(
        result.charges,
        (-0.625027256852178, 0.312699289222392, 0.312327967629787),
        atol=5.0e-15,
        rtol=0.0,
    )
    _assert_parity(
        "electrostatics", result.energy_hartree, result.gradient_hartree_per_bohr
    )


def test_libxtb_parity_d3_two_body() -> None:
    topology_charges = np.asarray(
        (-0.570632781827557611, 0.285316390913778806, 0.285316390913778917)
    )
    d3_record = GfnffPreparedD3Layer.from_reference_parameters(
        ATOMIC_NUMBERS, topology_charges
    ).record(3)
    coordination_record = GfnffPreparedCoordinationLayer(COVALENT_RADII_BOHR).record(3)
    result = GFNFFD3Session(d3_record, coordination_record).evaluate(XYZ_BOHR)
    _assert_parity("dispersion", result.energy_hartree, result.gradient_hartree_per_bohr)


def _complete_water_model() -> dict[str, object]:
    bonds = np.asarray(((0, 1), (0, 2)), dtype=np.intp)
    reference = np.asarray((1.6241642200262532, 1.6241529410609519))
    coefficients = np.asarray(((0.2603309031503853, 0.1534269451686646),) * 2)
    repz = np.asarray((6.0, 1.0, 1.0))
    repa = np.asarray((2.262269, 2.639785, 2.639785))
    repan = np.asarray((0.847242, 1.071395, 1.071395))
    hh_scale_override = 1.01152794383040523 / np.sqrt(repan[1] * repan[2])
    cutoff_squared = 0.595 * (COVALENT_RADII_BOHR[0] + COVALENT_RADII_BOHR[1]) ** 2
    seed = {
        "schema": "matrix.zaff.diagonal_seed.v2",
        "atoms": ["O", "H", "H"],
        "topology_bonds": bonds.tolist(),
        "bonds": [],
    }
    return compile_gfnff_migration_model(
        seed,
        GfnffPreparedBondLayer(
            bonds=tuple(map(tuple, bonds.tolist())),
            amplitudes_hartree=np.full(2, -0.138077009113788673),
            exponents_per_bohr2=np.full(2, 0.649706251375999910),
            reference_distances_bohr=reference,
            reference_cn_coefficients_bohr=coefficients,
            coordination_numbers=COORDINATION,
        ),
        GfnffPreparedCoordinationLayer(COVALENT_RADII_BOHR),
        eeq=GfnffPreparedEEQLayer(
            electronegativities_hartree=np.asarray((-1.721201, -1.227054, -1.227054)),
            cn_coefficients_hartree=np.asarray((0.157353, 0.008904, 0.008904)),
            gaussian_alpha_bohr2=np.asarray(
                (0.850943490631280941, 0.342305734761000069, 0.342305734761000069)
            ),
            hardness_hartree=np.asarray(
                (0.0543589172741336321, -0.471253311273102327, -0.471253311273102382)
            ),
            fragment_ids=np.zeros(3, dtype=np.intp),
            fragment_charges=np.asarray((0.0,)),
            tolerance=1.0e-14,
            maximum_iterations=1000,
        ),
        repulsion=GfnffPreparedRepulsionLayer(
            bonded_pairs=tuple(map(tuple, bonds.tolist())),
            bonded_amplitudes_hartree_bohr=(
                repz[bonds[:, 0]] * repz[bonds[:, 1]] * 1.7583
            ),
            bonded_exponents_per_bohr3over2=np.sqrt(
                repa[bonds[:, 0]] * repa[bonds[:, 1]]
            ),
            nonbonded_amplitude_factors=repz * np.sqrt(0.4270),
            nonbonded_exponent_factors=repan,
            nonbonded_class_codes=np.asarray((3, 1, 1), dtype=np.intp),
            scale_override_pairs=((1, 2),),
            scale_override_values=np.asarray((hh_scale_override,)),
        ),
        d3_two_body=GfnffPreparedD3Layer.from_reference_parameters(
            ATOMIC_NUMBERS,
            np.asarray((-0.570632781827557611, 0.285316390913778806, 0.285316390913778917)),
        ),
        valence=GfnffPreparedValenceLayer(
            angle_atoms=((2, 0, 1),),
            angle_parameters=np.asarray(
                ((1.74532925199432953, 0.292240402115107489, cutoff_squared, cutoff_squared),)
            ),
        ),
        nci=GfnffPreparedNCILayer(coverage_certified=True),
    )


def test_link_native_gfnff_session_and_explicit_reference_boundary(tmp_path, monkeypatch):
    import json
    import matrix_xtb
    from matrix_link import QMScanBackend, ScanPoint
    from matrix_link.scan import _prepare_gfnff_session, _run_gfnff_scan_point

    def forbidden(*args, **kwargs):
        raise AssertionError("production GFN-FF must not call libxtb")

    monkeypatch.setattr(matrix_xtb, "GfnffSession", forbidden)
    model = _complete_water_model()
    path = tmp_path / "water.json"
    path.write_text(json.dumps(model), encoding="utf-8")
    spec = QMScanBackend(name="gfnff", force_field=path, processors=1)
    xyz = XYZ_BOHR * BOHR_TO_ANGSTROM
    session = _prepare_gfnff_session(spec, ("O", "H", "H"), xyz)
    first = session.evaluate(xyz)
    second = session.evaluate(xyz)
    assert first.charges is not None
    assert second.charges is None
    assert first.energy_hartree == pytest.approx(sum(v[0] for v in ORACLE.values()), abs=ENERGY_ATOL)
    np.testing.assert_allclose(first.gradient_hartree_per_bohr.reshape(-1, 3),
                               sum(v[1] for v in ORACLE.values()), atol=GRADIENT_ATOL, rtol=0)
    result = _run_gfnff_scan_point(spec, ("O", "H", "H"), ScanPoint(0, 0., xyz), session)
    assert result.execution["engine"] == "matrix_gfnff"
    assert result.execution["reference_only"] is False
    assert result.execution["process_launches"] == 0
    from matrix_link import GeometryEvaluationService
    service = object.__new__(GeometryEvaluationService)
    service.backend = spec
    service.atoms = ("O", "H", "H")
    service._gfnff_session = session
    optimizer_result = service._evaluate_builtin_backend(ScanPoint(1, 0., xyz), tag="test")
    assert optimizer_result.execution["optimizer_transport"] == "direct_in_process_no_scan_artifacts"
    assert optimizer_result.energy_hartree == result.energy_hartree
    with pytest.raises(ValueError, match="requires force_field"):
        _prepare_gfnff_session(QMScanBackend(name="gfnff"), ("O", "H", "H"), xyz)
    with pytest.raises(ValueError, match="requires the native calculator"):
        _run_gfnff_scan_point(spec, ("O", "H", "H"), ScanPoint(0, 0., xyz), object())
    with pytest.raises(AssertionError, match="must not call libxtb"):
        _prepare_gfnff_session(QMScanBackend(name="gfnff_reference"), ("O", "H", "H"), xyz)


def test_native_curvatures_are_analytic_and_sum_multiple_torsions():
    from types import SimpleNamespace
    from matrix_zaff.gfnff_session import NativeGFNFFCurvatures

    runtime = GFNFFDynamicsRuntime(_complete_water_model())
    provider = NativeGFNFFCurvatures(runtime)
    primitives = [SimpleNamespace(function="R", atoms=(1, 2)),
                  SimpleNamespace(function="A", atoms=(3, 1, 2))]
    values, matches = provider.primitive_curvatures(primitives, XYZ_BOHR * BOHR_TO_ANGSTROM)
    bond = runtime.bond_records[0]
    assert values[0] == pytest.approx(-2 * bond["amplitude_hartree"] * bond["exponent_per_angstrom2"])
    theta, force = runtime.valence.angle_parameters[0, :2]
    assert values[1] == pytest.approx(2 * force * np.sin(theta)**2)
    assert matches == {"R": 1, "A": 1, "D": 0}

    xyz = np.array([[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., -1., 0.]])
    valence = GFNFFValenceModel(
        angle_atoms=np.empty((0, 3)), angle_parameters=np.empty((0, 4)),
        torsion_atoms=np.tile([0, 1, 2, 3], (9, 1)),
        torsion_parameters=np.tile([1, 3, 0., .002, 1., 1., 1.], (9, 1)),
        special_torsion_atoms=np.array([[0, 1, 2, 3]]),
        special_torsion_amplitudes_hartree=np.array([.001]),
    )
    provider = NativeGFNFFCurvatures(SimpleNamespace(natoms=4, bond_records=[], valence=valence))
    values, _ = provider.primitive_curvatures([SimpleNamespace(function="D", atoms=(1, 2, 3, 4))], xyz)
    assert values[0] == pytest.approx(9 * 3**2 * .002 + 4 * .001)


def test_complete_calculator_matches_libxtb_total_energy_and_gradient() -> None:
    model = _complete_water_model()
    assert model["gfnff_migration"]["calculator_ready"] is True
    assert_complete_gfnff_model(model)
    runtime = GFNFFDynamicsRuntime(model)

    result = runtime.evaluate(XYZ_BOHR)
    reference_energy = float(sum(energy for energy, _gradient in ORACLE.values()))
    reference_gradient = np.sum(
        np.stack([gradient for _energy, gradient in ORACLE.values()]), axis=0
    )
    np.testing.assert_allclose(
        result.energy_hartree, reference_energy, atol=ENERGY_ATOL, rtol=0.0
    )
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr.reshape(-1, 3),
        reference_gradient,
        atol=GRADIENT_ATOL,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        result.eeq_charges,
        (-0.625027256852178, 0.312699289222392, 0.312327967629787),
        atol=5.0e-15,
        rtol=0.0,
    )
    assert result.execution["matrix_storage"] == "MATRIX_FREE"
    assert result.execution["coordination_rebuild_count"] == 1
    assert result.execution["linear_scaling_required"] is True
    assert result.execution["linear_scaling_certified"] is True
    assert result.execution["long_range_backend"] == "direct"

    repeated = runtime.evaluate(XYZ_BOHR)
    np.testing.assert_array_equal(
        repeated.gradient_hartree_per_bohr, result.gradient_hartree_per_bohr
    )
    assert repeated.execution["coordination_reuse_count"] == 1


def _uncached_components(model, xyz):
    """Independent pre-optimization assembly, including three CN evaluations."""
    from matrix_zaff import GFNFFD3Model

    runtime = GFNFFDynamicsRuntime(model)
    cpairs = runtime._filtered_pairs(
        runtime.coordination_neighbors, xyz, runtime.coordination_cutoff_bohr
    )
    dpairs = runtime._filtered_pairs(
        runtime.dispersion_neighbors, xyz, runtime.dispersion_cutoff_bohr
    )
    bond_energy, bond_gradient, _, cn = runtime._bond_model(cpairs).evaluate(
        xyz * BOHR_TO_ANGSTROM
    )
    components = (
        GFNFFEEQModel.from_records(runtime.eeq_record, runtime.coordination_record, cpairs).evaluate(xyz),
        GFNFFD3Model.from_records(
            runtime.d3_record, runtime.coordination_record, cpairs, dpairs
        ).evaluate(xyz),
        runtime.repulsion.evaluate(xyz), runtime.valence.evaluate(xyz), runtime.nci.evaluate(xyz),
    )
    energy = bond_energy + sum(item.energy_hartree for item in components)
    gradient = bond_gradient.reshape(-1) * BOHR_TO_ANGSTROM
    for item in components:
        gradient = gradient + item.gradient_hartree_per_bohr
    return energy, gradient, cn


def test_complete_shared_cn_matches_independent_components_on_moving_geometry(monkeypatch):
    from matrix_zaff import GFNFFD3Model

    model = _complete_water_model()
    runtime = GFNFFDynamicsRuntime(model, profile=True)
    geometries = [XYZ_BOHR.copy() for _ in range(3)]
    geometries[1][1] += (0.07, -0.02, 0.03)
    geometries[2][2] += (-0.10, 0.04, -0.05)
    expected = [_uncached_components(model, xyz) for xyz in geometries]

    def duplicate_cn(*args, **kwargs):
        raise AssertionError("EEQ/D3 must consume the current shared CN state")

    monkeypatch.setattr(GFNFFEEQModel, "_coordination", duplicate_cn)
    monkeypatch.setattr(GFNFFD3Model, "_coordination", duplicate_cn)
    for xyz, (energy, gradient, cn) in zip(geometries, expected, strict=True):
        result = runtime.evaluate(xyz)
        assert result.energy_hartree == pytest.approx(energy, abs=2e-14, rel=0)
        np.testing.assert_allclose(result.gradient_hartree_per_bohr, gradient, atol=2e-13, rtol=0)
        np.testing.assert_allclose(result.coordination_numbers, cn, atol=2e-14, rtol=0)
        assert result.execution["coordination_evaluations"] == 1
        assert result.execution["parameter_rebuild_count"] == 1
        assert set(result.execution["component_seconds"]) == {
            "neighbor_lists_and_parameters", "bond_and_coordination", "eeq",
            "dispersion", "repulsion", "angle_torsion", "nci", "assembly",
        }


def test_complete_parameters_refresh_on_cutoff_crossing_without_verlet_rebuild():
    model = _complete_water_model()
    model["gfnff_coordination"]["cutoff_angstrom"] = 1.85 * BOHR_TO_ANGSTROM
    model["gfnff_d3_two_body"]["cutoff_bohr"] = 1.85
    runtime = GFNFFDynamicsRuntime(model)
    first = runtime.evaluate(XYZ_BOHR)
    displaced = XYZ_BOHR.copy()
    displaced[1, 0] += 0.15
    second = runtime.evaluate(displaced)
    energy, gradient, _ = _uncached_components(model, displaced)
    assert second.energy_hartree == pytest.approx(energy, abs=2e-14, rel=0)
    np.testing.assert_allclose(second.gradient_hartree_per_bohr, gradient, atol=2e-13, rtol=0)
    assert second.execution["coordination_pair_count"] < first.execution["coordination_pair_count"]
    assert second.execution["coordination_rebuild_count"] == 1
    assert second.execution["dispersion_rebuild_count"] == 1
    assert second.execution["parameter_rebuild_count"] == 2
    restored = runtime.evaluate(XYZ_BOHR)
    np.testing.assert_array_equal(restored.gradient_hartree_per_bohr, first.gradient_hartree_per_bohr)
    assert restored.execution["parameter_rebuild_count"] == 3


def test_complete_shared_cn_fallback_and_result_ownership(monkeypatch):
    from types import SimpleNamespace
    import matrix_zaff.gfnff_runtime as runtime_module

    model = _complete_water_model()
    native = GFNFFDynamicsRuntime(model).evaluate(XYZ_BOHR)
    monkeypatch.setattr(runtime_module, "native_zaff_backend", lambda _: SimpleNamespace(accelerated=False))
    runtime = GFNFFDynamicsRuntime(model)
    fallback = runtime.evaluate(XYZ_BOHR)
    assert fallback.energy_hartree == pytest.approx(native.energy_hartree, abs=2e-14, rel=0)
    np.testing.assert_allclose(fallback.gradient_hartree_per_bohr, native.gradient_hartree_per_bohr, atol=2e-13, rtol=0)
    snapshot = fallback.gradient_hartree_per_bohr.copy()
    moved = XYZ_BOHR.copy()
    moved[1, 0] += 0.1
    runtime.evaluate(moved)
    np.testing.assert_array_equal(fallback.gradient_hartree_per_bohr, snapshot)
    assert not fallback.gradient_hartree_per_bohr.flags.writeable


def test_complete_calculator_implements_common_potential_session(tmp_path) -> None:
    model = _complete_water_model()
    field = ZaffForceField(
        atoms=("O", "H", "H"),
        reference_coordinates_angstrom=XYZ_BOHR * BOHR_TO_ANGSTROM,
        energy_reference_hartree=0.0,
        gradient_reference_hartree_per_bohr=np.zeros(9),
        hessian_hartree_per_bohr2=np.zeros((9, 9)),
        metadata={"diagonal_seed_model": model},
    )
    artifact_path = save_force_field(tmp_path / "water-gfnff.zaff.json", field)
    session = ZaffBackend().prepare(
        PotentialSystem(("O", "H", "H")), model=str(artifact_path)
    )
    assert isinstance(session, GFNFFSession)
    result = session.energy_gradient(XYZ_BOHR * BOHR_TO_ANGSTROM)
    reference_energy = float(sum(energy for energy, _gradient in ORACLE.values()))
    reference_gradient = np.sum(
        np.stack([gradient for _energy, gradient in ORACLE.values()]), axis=0
    )
    assert session.capabilities.maximum_derivative_order is DerivativeOrder.HESSIAN
    np.testing.assert_allclose(result.energy_hartree, reference_energy, atol=ENERGY_ATOL, rtol=0.0)
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr.reshape(-1, 3),
        reference_gradient,
        atol=GRADIENT_ATOL,
        rtol=0.0,
    )
    assert result.execution["runtime"] == "GFNFF_COMPLETE_RESIDENT"
    assert result.execution["derivative_fallback"] is None
    second_order = session.energy_gradient_hessian(
        XYZ_BOHR * BOHR_TO_ANGSTROM
    )
    assert second_order.hessian_hartree_per_bohr2.shape == (9, 9)
    assert second_order.execution["derivative_fallback"] == (
        "analytic-gradient-central-difference"
    )
