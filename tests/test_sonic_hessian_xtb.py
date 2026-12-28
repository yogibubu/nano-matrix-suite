from pathlib import Path
import numpy as np
import pytest


@pytest.fixture(params=['water_dimer','ethanol','benzene'])
def sonic_case(tmp_path,request):
    from matrix_chem import preprocess_to_enriched_xyz,write_validation_section
    from matrix_fragments import write_fragment_build_section,write_interaction_center_section
    from matrix_oracle import write_oracle_sonic_contract_from_xyzin
    from matrix_smith import write_gic_definition_from_oracle_contract
    root=Path(__file__).resolve().parents[1]
    path=tmp_path/'dimer.xyzin'
    preprocess_to_enriched_xyz(root/f'packages/matrix-oracle/src/matrix_oracle/data/examples/{request.param}.xyz',path)
    write_fragment_build_section(path);write_validation_section(path);write_interaction_center_section(path)
    write_oracle_sonic_contract_from_xyzin(path);write_gic_definition_from_oracle_contract(path)
    return path


def test_sh_action_and_link_seed_use_same_xtb_matrix(sonic_case,monkeypatch):
    from matrix_smith.sonic_hessian import build_sonic_hessian
    from matrix_chem.lindh_operator import SimpleLindhOperator
    # Matrix-free construction must not call the dense realization.
    original=SimpleLindhOperator.dense
    monkeypatch.setattr(SimpleLindhOperator,'dense',lambda *a:pytest.fail('dense Cartesian construction'))
    sh=build_sonic_hessian(sonic_case)
    monkeypatch.setattr(SimpleLindhOperator,'dense',original)
    from matrix_link.optimizer import coordinate_model_from_xyzin,_optimizer_directions_at_geometry,_initial_optimizer_hessian_selection,OptimizerSettings
    from matrix_link.scan import ANGSTROM_TO_BOHR
    from matrix_chem import read_enriched_xyz
    geometry=read_enriched_xyz(sonic_case);xyz=np.asarray(geometry.coordinates_angstrom)
    model=coordinate_model_from_xyzin(sonic_case,kind='sonic',task_regime='MINIMUM')
    j=_optimizer_directions_at_geometry(model,model.sonic_definition,xyz).T/ANGSTROM_TO_BOHR
    expected=sh.dense(j)
    # Independent complete diagonalization is allowed only in this small test.
    # It catches missed multiplicities in the matrix-free spectral solver.
    from matrix_chem.structural_corrections import BOHR_TO_ANGSTROM
    from matrix_chem.lindh_hessian import _anc_rigid_mode_indices
    hx=sh.raw.dense(np.eye(xyz.size)*BOHR_TO_ANGSTROM)
    w,vectors=np.linalg.eigh(hx)
    rigid=_anc_rigid_mode_indices(w,vectors,xyz/BOHR_TO_ANGSTROM,linear=False)
    values=np.clip(w,1.e-4,5.)
    values[list(rigid)]=0.
    jb=j/BOHR_TO_ANGSTROM
    np.testing.assert_allclose(expected,jb.T@((vectors*values)@vectors.T)@jb,atol=1.e-8,rtol=1.e-8)
    actual,source=_initial_optimizer_hessian_selection(model,OptimizerSettings(),initial_hessian=None,
        atoms=geometry.atoms,coordinates_angstrom=xyz,xyzin_path=sonic_case)
    assert source=='sonic-hessian-sh-xtb-anc-congruence'
    np.testing.assert_allclose(actual,expected,atol=1.e-10)
    v=np.random.default_rng(12).normal(size=len(model.labels))
    np.testing.assert_allclose(sh.realize(lambda x:j@x,lambda x:j.T@x)(v),actual@v,atol=1.e-10)
    assert np.linalg.eigvalsh(actual).min()>0
    supplied=np.eye(len(model.labels))*2
    retained,_=_initial_optimizer_hessian_selection(model,OptimizerSettings(),initial_hessian=supplied,
        atoms=geometry.atoms,coordinates_angstrom=xyz,xyzin_path=sonic_case)
    np.testing.assert_array_equal(retained,supplied)


def test_linear_pair_uses_five_rigid_modes_and_xtb_upper_cap(tmp_path):
    from matrix_smith.sonic_hessian import build_sonic_hessian
    from matrix_chem.structural_corrections import BOHR_TO_ANGSTROM
    path=tmp_path/'pair.xyz'
    path.write_text('2\nshort pair for spectral-cap audit\nH 0 0 0\nH 0.1 0 0\n')
    sh=build_sonic_hessian(path)
    h=sh.dense(np.eye(6)*BOHR_TO_ANGSTROM)
    values=np.linalg.eigvalsh(h)
    np.testing.assert_allclose(values[:5],0.,atol=1.e-10)
    assert values[-1]==pytest.approx(5.,abs=1.e-10)


@pytest.mark.parametrize("pair_tolerance", [None, 1.e-4])
def test_stretched_linear_pair_floors_only_the_vibrational_mode(tmp_path, pair_tolerance):
    from matrix_chem.structural_corrections import BOHR_TO_ANGSTROM
    from matrix_oracle import build_initial_hessian

    path = tmp_path / "pair.xyz"
    path.write_text("2\nsoft stretch\nH 0 0 0\nH 8 0 0\n")
    sh = build_initial_hessian(path, pair_error_tolerance=pair_tolerance)
    stretch = np.array([1., 0., 0., -1., 0., 0.]) / np.sqrt(2.)
    assert stretch @ sh.raw.cartesian_action(stretch) * BOHR_TO_ANGSTROM**2 < 1.e-4
    hessian = np.column_stack([sh.cartesian_action(column) for column in np.eye(6)])
    expected = 1.e-4 * np.outer(stretch, stretch)
    np.testing.assert_allclose(hessian * BOHR_TO_ANGSTROM**2, expected, atol=1.e-10)
    assert sh.audit["damping_shift"] == 0.


def test_oracle_owns_construction_smith_reuses_without_rebuilding(sonic_case,monkeypatch):
    import matrix_oracle
    from matrix_smith.sonic_hessian import build_sonic_hessian
    source=matrix_oracle.build_initial_hessian(sonic_case)
    assert source.audit['owner']=='ORACLE'
    assert not source.coordinates_angstrom.flags.writeable
    monkeypatch.setattr(matrix_oracle,'build_initial_hessian',lambda *a,**kw:pytest.fail('rebuilt ORACLE operator'))
    sh=build_sonic_hessian(sonic_case,oracle_hessian=source)
    assert sh.oracle_hessian is source
    assert sh.audit['source_owner']=='ORACLE'
    assert sh.audit['owner']=='SMITH'
    with pytest.raises(ValueError,match='geometry'):
        build_sonic_hessian(sonic_case,oracle_hessian=source,coordinates_angstrom=source.coordinates_angstrom+.01)
