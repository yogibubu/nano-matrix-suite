"""Gaussian/native-chart ingestion, frame transport and bounded real inputs."""
from pathlib import Path
import numpy as np
import pytest
from matrix_trinity.vibronic_gaussian import (read_gaussian_vibronic_data,
    align_gaussian_vibronic_data, gaussian_force_field_in_esalc, gaussian_esalc_vibronic_model)

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/'docs/reports/sati_tutorial_20261020'


def test_reformed_mass_padding_and_target_electronic_derivatives():
    for name, n in [('anthracene_pbe0_S1FC-f.fchk', 24), ('p-terphenyl_cyhex_PBE0_S1FC-f.fchk', 32)]:
        data = read_gaussian_vibronic_data(REPORT/'inputs'/name)
        assert data['masses_amu'].shape == (n,)
        assert np.all(data['masses_amu'] > 0)
        assert data['electronic']['electric_gradient_cartesian'].shape == (3, 3*n)
        assert data['electronic']['target_state'] == 1
    data = read_gaussian_vibronic_data(REPORT/'inputs/anthracene_pbe0_S1FC-f.fchk')
    assert data['electronic']['derivative_zero_cartesian_columns'] == 51


def test_alignment_rotates_all_tensors_and_preserves_chirality():
    rng = np.random.default_rng(9); n = 5
    xyz = rng.normal(size=(n, 3)); gradient = rng.normal(size=3*n)
    h = rng.normal(size=(3*n, 3*n)); h += h.T
    mu = rng.normal(size=3); derivative = rng.normal(size=(3, 3*n))
    original = dict(atomic_numbers=np.arange(1, n+1), masses_amu=np.arange(1, n+1),
        coordinates_bohr=xyz, gradient_hartree_per_bohr=gradient, hessian_hartree_per_bohr2=h,
        electronic=dict(transition_dipole_au=mu, electric_gradient_cartesian=derivative))
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    transform = np.kron(np.eye(n), rotation.T)
    moved = dict(original, coordinates_bohr=xyz @ rotation+[3., 4., 5.],
        gradient_hartree_per_bohr=transform @ gradient, hessian_hartree_per_bohr2=transform @ h @ transform.T,
        electronic=dict(transition_dipole_au=rotation.T @ mu, electric_gradient_cartesian=rotation.T @ derivative @ transform.T))
    restored = align_gaussian_vibronic_data(moved, original)
    for name in ('coordinates_bohr', 'gradient_hartree_per_bohr', 'hessian_hartree_per_bohr2'):
        np.testing.assert_allclose(restored[name], original[name], atol=2e-14)
    np.testing.assert_allclose(restored['electronic']['electric_gradient_cartesian'], derivative, atol=2e-14)
    np.testing.assert_allclose(restored['electronic']['transition_dipole_au'], mu, atol=2e-14)
    np.testing.assert_allclose(np.linalg.det(restored['alignment']['rotation']), 1, atol=1e-14)


def test_native_curvature_step_and_unstable_field_fail_closed():
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_gaussian.fchk import BOHR_TO_ANGSTROM
    definition = read_gic_definition_from_xyzin(REPORT/'anthracene.xyzin')
    initial = read_gaussian_vibronic_data(REPORT/'inputs/anthracene_pbe0_S0-f.fchk')
    reference = dict(initial, coordinates_bohr=np.asarray(definition.reference_coordinates_angstrom)/BOHR_TO_ANGSTROM)
    initial = align_gaussian_vibronic_data(initial, reference)
    vertical = align_gaussian_vibronic_data(read_gaussian_vibronic_data(REPORT/'inputs/anthracene_pbe0_S1FC-f.fchk'), initial)
    first, _, diagnostics = gaussian_force_field_in_esalc(vertical, definition, curvature_step_bohr=1e-4)
    fine, _, _ = gaussian_force_field_in_esalc(vertical, definition, curvature_step_bohr=5e-5)
    np.testing.assert_allclose(first.force_constants_hartree, fine.force_constants_hartree, atol=2e-9, rtol=1e-6)
    assert diagnostics['right_inverse_error'] < 1e-12
    # Instability must be diagnosed after the full gradient-curvature transform.
    if np.min(np.linalg.eigvalsh(first.force_constants_hartree)) <= 0:
        with pytest.raises(ValueError, match='stable'):
            first.modes()


def test_anthracene_ht_ambiguity_is_rejected():
    from matrix_smith import build_vibronic_esalc_chart
    definition = build_vibronic_esalc_chart(REPORT/'anthracene.xyzin')
    initial = read_gaussian_vibronic_data(REPORT/'inputs/anthracene_pbe0_S0-f.fchk')
    final = read_gaussian_vibronic_data(REPORT/'inputs/anthracene_pbe0_S1-f.fchk')
    with pytest.raises(ValueError, match='complete Cartesian'):
        gaussian_esalc_vibronic_model(initial, final, definition, herzberg_teller=True)


def test_actual_d2_chart_has_full_rank_and_covariant_irrep_multiplicities():
    from collections import Counter
    from matrix_smith import (build_gic_definition_from_xyzin, build_gic_b_matrix,
                              validate_molecular_vibrational_irrep_counts)
    from matrix_chem import read_molecular_symmetry
    path = REPORT/'p-terphenyl.xyzin'
    definition = build_gic_definition_from_xyzin(path, symmetrize=True)
    assert Counter(g.irrep for g in definition.gics) == Counter(A=22, B1=24, B2=24, B3=20)
    assert np.linalg.matrix_rank(np.asarray(build_gic_b_matrix(definition).rows)) == 90
    validate_molecular_vibrational_irrep_counts(definition, symmetry_operations=read_molecular_symmetry(path).operations)


@pytest.mark.parametrize('group', ['C2v', 'D2', 'Td'])
def test_local_projection_failure_reaches_existing_general_selector(monkeypatch, group):
    import matrix_smith.symmetrization as module
    from matrix_smith.models import GICPointGroupOperation, GICPrimitive, FrozenGIC
    primitive = GICPrimitive(identifier='P001', name='R12', family='STRETCH', function='R', atoms=(1, 2))
    gic = FrozenGIC('GIC001', 'R12', 'STRETCH', 'UNASSIGNED', 'P001', 'R(1,2)', (('P001', 1.),))
    operations = (GICPointGroupOperation('E', tuple(map(tuple, np.eye(3))), (1, 2)),
                  GICPointGroupOperation('C2', ((-1., 0., 0.), (0., -1., 0.), (0., 0., 1.)), (2, 1)))
    calls = []; expected = (('audited-global-result',), object())
    monkeypatch.setattr(module, '_project_gic_block', lambda *a, **k: None)
    monkeypatch.setattr(module, '_apply_cartesian_interfragment_projector', lambda *a, **k: None)
    def global_selector(*a, **k): calls.append(k['point_group']); return expected
    monkeypatch.setattr(module, '_apply_rank_revealing_global_projector', global_selector)
    actual = module._apply_point_group_projector((gic,), (primitive,), point_group=group,
        symmetry_operations=operations, reference_coordinates_angstrom=np.array([[0., 0., 0.], [1., 0., 0.]]))
    assert actual is expected
    assert calls == [group]


def test_full_oracle_valence_dic_is_regular_at_both_electronic_minima():
    from matrix_smith import build_vibronic_valence_chart, build_gic_b_matrix, evaluate_gic_values
    from matrix_gaussian.fchk import BOHR_TO_ANGSTROM
    d=build_vibronic_valence_chart(REPORT/'p-terphenyl.xyzin')
    assert len(d.gics)==90
    assert not any(p.function in {'SOOP','SYCART'} for p in d.primitives)
    assert all(p.chart=='PERIODIC_CONTINUATION' for p in d.primitives if p.function=='D')
    reference=read_gaussian_vibronic_data(REPORT/'inputs/p-terphenyl_cyhex_PBE0_S0-f.fchk')
    reference=align_gaussian_vibronic_data(reference,dict(reference,coordinates_bohr=np.asarray(d.reference_coordinates_angstrom)/BOHR_TO_ANGSTROM))
    for name in ('S0','S1'):
        data=align_gaussian_vibronic_data(read_gaussian_vibronic_data(REPORT/f'inputs/p-terphenyl_cyhex_PBE0_{name}-f.fchk'),reference)
        xyz=data['coordinates_bohr']*BOHR_TO_ANGSTROM
        b=np.asarray(build_gic_b_matrix(d,coordinates_angstrom=xyz).rows)
        assert np.linalg.matrix_rank(b)==90
        assert np.linalg.cond(b)<100
        angle=.41
        rotation=np.array([[np.cos(angle),-np.sin(angle),0.],[np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])
        np.testing.assert_allclose(evaluate_gic_values(d,coordinates_angstrom=xyz@rotation+[2.,-3.,4.]),
            evaluate_gic_values(d,coordinates_angstrom=xyz),atol=1e-13)


def test_valence_chart_curvature_refinement_at_vertical_point():
    from matrix_smith import build_vibronic_valence_chart
    from matrix_gaussian.fchk import BOHR_TO_ANGSTROM
    d=build_vibronic_valence_chart(REPORT/'p-terphenyl.xyzin')
    a=read_gaussian_vibronic_data(REPORT/'inputs/p-terphenyl_cyhex_PBE0_S1FC-f.fchk')
    reference=dict(a,coordinates_bohr=np.asarray(d.reference_coordinates_angstrom)/BOHR_TO_ANGSTROM)
    a=align_gaussian_vibronic_data(a,reference)
    coarse,_,audit=gaussian_force_field_in_esalc(a,d,curvature_step_bohr=1e-4)
    fine,_,_=gaussian_force_field_in_esalc(a,d,curvature_step_bohr=5e-5)
    np.testing.assert_allclose(coarse.force_constants_hartree,fine.force_constants_hartree,rtol=1e-6,atol=2e-9)
    assert not audit['frozen_cartesian_primitives']
    assert audit['rigid_rotation_relative_leakage'] < 1e-14
    assert np.min(coarse.modes()[0]) > 0


def test_native_esalc_preserves_explicit_inter_ring_torsions_at_both_minima():
    from dataclasses import replace
    from matrix_smith import build_vibronic_esalc_chart,audit_vibronic_torsion_retention
    from matrix_gaussian.fchk import BOHR_TO_ANGSTROM
    d=build_vibronic_esalc_chart(REPORT/'p-terphenyl.xyzin')
    a=read_gaussian_vibronic_data(REPORT/'inputs/p-terphenyl_cyhex_PBE0_S0-f.fchk')
    a=align_gaussian_vibronic_data(a,dict(a,coordinates_bohr=np.asarray(d.reference_coordinates_angstrom)/BOHR_TO_ANGSTROM))
    for label in ('S0','S1'):
        field=align_gaussian_vibronic_data(read_gaussian_vibronic_data(REPORT/f'inputs/p-terphenyl_cyhex_PBE0_{label}-f.fchk'),a)
        audit=audit_vibronic_torsion_retention(d,coordinates_angstrom=field['coordinates_bohr']*BOHR_TO_ANGSTROM)
        assert audit['bridge_rotor_count']==audit['explicit_torsional_motion_rank']==2
        assert all(item['retained_dihedrals']==4 for item in audit['protected_bonds'])
    # A full-rank chart whose torsion directions were relabelled as another
    # chemical family must not pass this semantic/physical retention gate.
    erased=replace(d,gics=tuple(replace(g,family='DELOCALIZED') if g.family=='TORSION' else g for g in d.gics))
    with pytest.raises(ValueError,match='torsional GICs'):
        audit_vibronic_torsion_retention(erased)


def test_frozen_soop_is_not_silently_extrapolated_between_minima():
    from matrix_smith import read_gic_definition_from_xyzin
    d=read_gic_definition_from_xyzin(REPORT/'p-terphenyl.xyzin')
    a=read_gaussian_vibronic_data(REPORT/'inputs/p-terphenyl_cyhex_PBE0_S0-f.fchk')
    b=read_gaussian_vibronic_data(REPORT/'inputs/p-terphenyl_cyhex_PBE0_S1-f.fchk')
    with pytest.raises(ValueError,match='curvilinear chart'):
        gaussian_esalc_vibronic_model(a,b,d)
