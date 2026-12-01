"""LINK composite forces enter MIFUNE without recomputing the potential."""

from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_mifune import LinkCompositeMifuneEvaluator, evaluator_capabilities
from matrix_mifune.link_composite import link_composite_factory


@pytest.mark.parametrize("flatten_gradient", (False, True))
def test_link_composite_uses_one_analytic_force_request_with_atomic_units(
    flatten_gradient: bool,
) -> None:
    calls: list[tuple[np.ndarray, bool]] = []

    class Session:
        def evaluate(self, coordinates_angstrom: np.ndarray, *, hessian: bool):
            calls.append((coordinates_angstrom.copy(), hessian))
            coordinates_bohr = coordinates_angstrom / BOHR_TO_ANGSTROM
            return SimpleNamespace(
                energy_hartree=float(np.sum(coordinates_bohr**2) / 2),
                gradient_hartree_per_bohr=(
                    coordinates_bohr.reshape(-1) if flatten_gradient else coordinates_bohr
                ),
            )

    evaluator = LinkCompositeMifuneEvaluator(Session())
    coordinates = np.array([[1.0, 0.0, -2.0], [0.0, 0.5, 0.0]])
    result = evaluator.energy_gradient(coordinates)
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0][0], coordinates * BOHR_TO_ANGSTROM)
    assert calls[0][1] is False
    np.testing.assert_allclose(result.gradient_hartree_per_bohr, coordinates)
    assert result.energy_hartree == 2.625
    assert evaluator_capabilities(evaluator).analytic_gradient


def test_keymaker_factory_requires_a_complete_composite_record(monkeypatch) -> None:
    import pytest

    with pytest.raises(ValueError, match="atoms and force_field"):
        link_composite_factory({"atoms": ["O"]})
    recorded = {}

    def create(_cls, atoms, **kwargs):
        recorded.update(atoms=atoms, **kwargs)
        return object()

    monkeypatch.setattr(LinkCompositeMifuneEvaluator, "from_force_field", classmethod(create))
    link_composite_factory({"atoms": ["O", "H", "H"], "force_field": "field.json"})
    assert recorded["atoms"] == ["O", "H", "H"]
    assert recorded["force_field"] == "field.json"


def test_composite_bond_orders_keep_the_native_gfn2_frame() -> None:
    class Session:
        def evaluate(self, coordinates_angstrom, *, hessian=False):
            raise AssertionError("bond-order request must not evaluate the composite force")

        def bond_order_matrix(self, coordinates_angstrom):
            np.testing.assert_allclose(coordinates_angstrom[1, 0], BOHR_TO_ANGSTROM)
            return np.array([[0.0, 0.7], [0.7, 0.0]])

    evaluator = LinkCompositeMifuneEvaluator(Session())
    orders = evaluator.bond_order_matrix(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    np.testing.assert_array_equal(orders, [[0.0, 0.7], [0.7, 0.0]])


def test_glycine_v4_composite_uses_native_gfn2_bond_orders() -> None:
    from matrix_chem import read_xyzin_geometry
    from matrix_gfn2 import GFN2Calculator

    root = Path(__file__).resolve().parents[1] / "docs/reports/glycine_II_v4_computed_trinity_20261005"
    geometry = read_xyzin_geometry(root / "working.xyzin")
    evaluator = LinkCompositeMifuneEvaluator.from_force_field(
        geometry.atoms,
        force_field=root / "residual-fit.zaff-field.json",
        required_fit_protocol_id="zaff-gfn2-residual-fit.v4",
    )
    actual = evaluator.bond_order_matrix(geometry.coordinates_angstrom / BOHR_TO_ANGSTROM)
    native = GFN2Calculator(geometry.atoms).evaluate_independent(
        geometry.coordinates_angstrom, compute_cm5=False, compute_bond_orders=True,
    )
    np.testing.assert_allclose(actual, np.asarray(native.bond_orders), rtol=0.0, atol=1.0e-13)
