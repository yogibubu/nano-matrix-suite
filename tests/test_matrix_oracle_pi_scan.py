"""Deformable top certification without assuming a pointwise rigid Cn top."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import (
    MolecularGeometry, OraclePermutationInversion, analyze_molecular_symmetry,
    build_permutation_inversion_symmetry, extend_permutation_inversion_from_scan,
    PIExpansionLimit,
)
import importlib.util

_fixture_spec = importlib.util.spec_from_file_location("pi_fixture", Path(__file__).with_name("test_matrix_oracle_pi_lock.py"))
_fixture_module = importlib.util.module_from_spec(_fixture_spec)
_fixture_spec.loader.exec_module(_fixture_module)
methyl_fixture = _fixture_module.methyl_fixture


def deformed_scan():
    _,_,edges,old,q,frames,masses = methyl_fixture()
    for i in range(3):
        angle = q+i*2*np.pi/3
        frames[:,3+i,:2] *= (1+.03*np.cos(angle))[:,None]
    geometry = MolecularGeometry(old.atoms,frames[0])
    symmetry = analyze_molecular_symmetry(geometry,distance_tolerance=1e-6,inertia_tolerance=1e-6,max_rotation_order=6)
    contract = build_permutation_inversion_symmetry(geometry,symmetry,bonds=tuple(edges),edge_labels=edges)
    return contract,q,frames,masses


def test_scan_certification_does_not_require_rigid_top():
    contract,q,frames,masses = deformed_scan()
    assert contract.order == 2 and not contract.rotors
    extended = extend_permutation_inversion_from_scan(contract,frames,masses,grid_shape=(len(q),))
    assert extended.order == 6
    assert len(extended.rotors) == 1
    rotor = extended.rotors[0]
    assert rotor.axis == (1,0) and rotor.order == 3
    assert rotor.certification == 'scan_translation' and len(rotor.scan_sha256) == 64
    assert rotor.maximum_deviation_angstrom < 1e-13
    payload = json.loads(json.dumps(extended.to_dict()))
    assert payload['scope'] == 'KINEMATIC_SCAN_CERTIFIED_BRIDGE_ROTORS'
    assert OraclePermutationInversion.from_dict(payload) == extended
    from jsonschema import Draft202012Validator
    schema = json.loads((Path(__file__).parents[1]/'docs/schemas/matrix.oracle.permutation_inversion.v1.json').read_text())
    Draft202012Validator(schema).validate(payload)
    # A changed path breaks the cycle. A graph automorphism is insufficient.
    broken = frames.copy(); broken[:,3,2] += .01
    identity = replace(contract,generators=(),generator_sources=(),operations=contract.operations[:1],words=((),))
    rejected = extend_permutation_inversion_from_scan(identity,broken,masses,grid_shape=(len(q),))
    assert rejected.order == 1 and not rejected.rotors
    with pytest.raises(PIExpansionLimit,match='candidate budget'):
        extend_permutation_inversion_from_scan(contract,frames,masses,grid_shape=(len(q),),max_candidates_per_top=1)


def test_real_qm_equilibrium_is_not_idealized_into_a_rigid_top(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, read_permutation_inversion_symmetry
    source = Path(__file__).parents[1]/'data/lcb26/geometries/PCS2/dimethyl_ether.xyz'
    target = tmp_path/'qm.xyzin'
    preprocess_to_enriched_xyz(source,target,source_kind='xyz')
    contract = read_permutation_inversion_symmetry(target)
    assert not contract.rotors
    assert any('NO_CERTIFIED_RIGID_CYCLE' in row for row in contract.rotor_diagnostics)
    # The measured optimized geometry needs scan evidence, not a looser
    # geometric tolerance or an assumed methyl-group permutation.
    assert contract.tolerance_angstrom == 1e-5


def test_automatic_smith_scan_extension(tmp_path,monkeypatch):
    contract,q,frames,masses = deformed_scan()
    geometry = MolecularGeometry(contract.atoms,frames[0])
    monkeypatch.setattr(_fixture_module,'methyl_fixture',lambda: (geometry,None,None,contract,q,frames,masses))
    _fixture_module.test_automatic_smith_handoff_sorted_grid(tmp_path)
