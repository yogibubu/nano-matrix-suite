from dataclasses import dataclass

import numpy as np

from matrix_architect.zaff_apriori import (
    ZaffAprioriCouplingPolicy,
    select_zaff_apriori_couplings,
)


@dataclass(frozen=True)
class Primitive:
    kind: str
    atoms: tuple[int, ...]


@dataclass(frozen=True)
class Factor:
    primitive_index: int


def test_apriori_catalog_uses_local_synthons_and_scale_separation():
    primitives = (
        Primitive("bond", (0, 1)),
        Primitive("angle", (0, 1, 2)),
        Primitive("bond", (3, 4)),
        Primitive("bond", (0, 5)),
    )
    terms = (
        (Factor(0),),
        (Factor(0), Factor(1)),
        (Factor(0), Factor(2)),
        (Factor(1), Factor(3)),
    )
    result = select_zaff_apriori_couplings(
        primitives,
        terms,
        ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5)),
        (6, 6, 8, 6, 1, 1),
        (1.0, 0.5, 1.0, 0.02),
        policy=ZaffAprioriCouplingPolicy(maximum_local_scale_ratio=8.0),
    )
    np.testing.assert_array_equal(result.retained, (True, True, False, False))
    assert result.diagonal_terms == 1
    assert result.local_synthon_terms == 1
    assert result.rejected_disconnected == 1
    assert result.rejected_scale_separation == 1


def test_apriori_catalog_preserves_geminal_xh_and_local_torsion():
    primitives = (
        Primitive("bond", (0, 1)),
        Primitive("bond", (0, 2)),
        Primitive("dihedral", (1, 0, 3, 4)),
        Primitive("angle", (0, 3, 4)),
    )
    result = select_zaff_apriori_couplings(
        primitives,
        ((Factor(0), Factor(1)), (Factor(2), Factor(3))),
        ((0, 1), (0, 2), (0, 3), (3, 4)),
        (6, 1, 1, 6, 6),
        (20.0, 1.0, 0.01, 1.0),
        policy=ZaffAprioriCouplingPolicy(maximum_local_scale_ratio=2.0),
    )
    np.testing.assert_array_equal(result.retained, (True, True))
    assert result.geminal_xh_exceptions == 1
    assert result.torsion_exceptions == 1


def test_apriori_catalog_can_admit_neighboring_synthons_explicitly():
    primitives = (
        Primitive("bond", (0, 1)),
        Primitive("bond", (2, 3)),
    )
    terms = ((Factor(0), Factor(1)),)
    topology = ((0, 1), (1, 2), (2, 3))
    numbers = (6, 6, 6, 6)
    scales = (1.0, 1.0)
    direct = select_zaff_apriori_couplings(
        primitives,
        terms,
        topology,
        numbers,
        scales,
    )
    adjacent = select_zaff_apriori_couplings(
        primitives,
        terms,
        topology,
        numbers,
        scales,
        policy=ZaffAprioriCouplingPolicy(maximum_primitive_gap=1),
    )
    np.testing.assert_array_equal(direct.retained, (False,))
    np.testing.assert_array_equal(adjacent.retained, (True,))


def test_apriori_catalog_is_available_without_harmonic_scales_at_zaff0():
    primitives = (
        Primitive("bond", (0, 1)),
        Primitive("angle", (0, 1, 2)),
    )
    result = select_zaff_apriori_couplings(
        primitives,
        ((Factor(0),), (Factor(0), Factor(1))),
        ((0, 1), (1, 2)),
        (6, 6, 8),
    )
    np.testing.assert_array_equal(result.retained, (True, True))
    assert result.rejected_scale_separation == 0
