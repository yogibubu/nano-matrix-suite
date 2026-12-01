from dataclasses import asdict

import numpy as np
import pytest

from matrix_architect.equilibrium_refit import (
    AngleEquilibriumTerm, RadialEquilibriumTerm, refit_valence_equilibria,
)
from matrix_zaff.bonded import BondOrderDampedAnglePotential, BondOrderRadialFactor
from matrix_zaff.radial import ExpPEPotential, MorsePotential


def example(radial_class=MorsePotential):
    q = np.array([.97, 1.01, 1.85, 1.72])
    radials = tuple(RadialEquilibriumTerm(i, radial_class(.2, r, 6. if radial_class is ExpPEPotential else 2.))
                    for i, r in enumerate(q[:2]))
    factors = [BondOrderRadialFactor(r, 1.0) for r in q[:2]]
    bends = tuple(AngleEquilibriumTerm((0, 1, a), BondOrderDampedAnglePotential(.15, q[a], *factors))
                  for a in (2, 3))
    return q, radials, bends


def derivatives(q, stretches, bends):
    g, h = np.zeros(len(q)), np.zeros((len(q), len(q)))
    for t in stretches:
        d = t.potential.derivatives(q[t.coordinate])
        g[t.coordinate] += d.first
        h[t.coordinate, t.coordinate] += d.second
    for t in bends:
        ix = list(t.coordinates)
        d = t.potential.derivatives(*q[ix])
        g[ix] += d.gradient
        h[np.ix_(ix, ix)] += d.hessian
    return g, h


@pytest.mark.parametrize("radial_class", [MorsePotential, ExpPEPotential])
def test_refit_preserves_equilibria_curvature_switches_and_depth(radial_class):
    q, stretches, bends = example(radial_class)
    original = [asdict(t) for t in stretches+bends]
    target = np.diag(derivatives(q, stretches, bends)[1])
    fixed_g = np.array([.02, .03, -.008, .012])
    fixed_k = np.array([-.05, -.04, .01, -.02])
    fitted_r, fitted_a, report = refit_valence_equilibria(
        q, target, fixed_g, fixed_k, stretches, bends, provenance={"donor": "test"})
    g, h = derivatives(q, fitted_r, fitted_a)
    np.testing.assert_allclose(g+fixed_g, 0., atol=1e-10)
    np.testing.assert_allclose(np.diag(h)+fixed_k, target, atol=1e-10)
    assert original == [asdict(t) for t in stretches+bends]
    for before, after in zip(stretches, fitted_r):
        assert type(before.potential) is type(after.potential)
        assert before.potential.epsilon == after.potential.epsilon
    for before, after in zip(bends, fitted_a):
        assert before.potential.bond1 is after.potential.bond1
        assert before.potential.bond2 is after.potential.bond2
    assert report["construction_only"] and not report["full_hessian_matched"]


def test_zero_explicit_field_is_identity():
    q, stretches, bends = example()
    diagonal = np.diag(derivatives(q, stretches, bends)[1])
    r, a, _ = refit_valence_equilibria(q, diagonal, q*0, q*0, stretches, bends,
                                    provenance={"donor": "test"})
    for old, new in zip(stretches, r):
        np.testing.assert_allclose(list(asdict(old.potential).values()), list(asdict(new.potential).values()), atol=1e-12)
    for old, new in zip(bends, a):
        assert old.potential.theta0 == pytest.approx(new.potential.theta0, abs=1e-12)
        assert old.potential.force_constant == pytest.approx(new.potential.force_constant, abs=1e-12)


def test_unrepresentable_curvature_and_linear_bend_fail_closed():
    q, stretches, bends = example()
    diagonal = np.diag(derivatives(q, stretches, bends)[1])
    with pytest.raises(ValueError, match="amplitude"):
        refit_valence_equilibria(q, diagonal, q*0, diagonal*2, stretches, bends,
                                provenance={"donor": "test"})
    q[2] = np.pi
    with pytest.raises(ValueError, match="two-component"):
        refit_valence_equilibria(q, diagonal, q*0, q*0, stretches, bends,
                                provenance={"donor": "test"})


def test_donor_full_curvature_is_not_stripped_twice():
    # A GFN-FF donor target contains its own electrostatics already. The new
    # explicit field is subtracted once; the donor electrostatics is NOT an
    # additional correction to the target total curvature.
    q, stretches, bends = example()
    total_donor = np.diag(derivatives(q, stretches, bends)[1]) + [.01, .02, .03, .04]
    new_fixed = np.array([-.03, -.04, .005, .008])
    r, a, _ = refit_valence_equilibria(q, total_donor, q*0, new_fixed, stretches, bends,
                                    provenance={"donor": "synthetic GFN-FF total"})
    np.testing.assert_allclose(np.diag(derivatives(q, r, a)[1])+new_fixed, total_donor, atol=1e-10)


def test_construction_bridge_preserves_specification_order_and_sources():
    from matrix_architect.force_field_pipeline import (
        SonicTermSpecification, prepare_equilibrium_refitted_terms,
    )
    q, stretches, bends = example()
    labels = ("r1", "r2", "theta1", "theta2")
    specs = [SonicTermSpecification("BEND", tuple(labels[i] for i in t.coordinates), t.potential, "GAFF")
             for t in bends]
    specs += [SonicTermSpecification("STRETCH", (labels[t.coordinate],), t.potential, "MM3") for t in stretches]
    original = tuple(specs)
    fitted, report = prepare_equilibrium_refitted_terms(
        specs, labels, coordinates=q,
        target_diagonal=np.diag(derivatives(q, stretches, bends)[1]),
        fixed_gradient=[.02, .03, -.008, .012], fixed_diagonal=q*0,
        provenance={"donor": "test"})
    assert original == tuple(specs)
    assert [s.family for s in fitted] == [s.family for s in specs]
    assert [s.local_labels for s in fitted] == [s.local_labels for s in specs]
    assert all(s.source in f.source for s, f in zip(specs, fitted))
    assert report["local_labels"] == list(labels)
    with pytest.raises(ValueError, match="unique"):
        prepare_equilibrium_refitted_terms(specs, ("r1",)*4, coordinates=q,
            target_diagonal=q, fixed_gradient=q*0, fixed_diagonal=q*0, provenance={"donor": "test"})
