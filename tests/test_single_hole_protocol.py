"""The reference protocol cannot promote an electronic packet to a ZAFF field."""
import json
import socket
import numpy as np
import pytest


def test_keymaker_resolves_the_same_geometry_reference_owner():
    from matrix_core import resolve_keymaker_protocol
    from matrix_core.protocol_library import load_keymaker_protocol_library
    protocol = resolve_keymaker_protocol('zaff_single_hole_reference')
    assert protocol.protocol_id == 'zaff-single-hole-reference.v1'
    assert protocol.owner_api == 'matrix_architect.reference_gate'
    assert protocol.action == 'run_single_hole_reference_protocol'
    assert load_keymaker_protocol_library().resolve_action(
        'prediction_assignment', 'architect.qualify_single_hole_reference').protocol_id == protocol.protocol_id


def test_keymaker_dispatches_and_blocks_failed_reference(tmp_path, monkeypatch):
    import matrix_architect.reference_gate as owner
    from matrix_gui.keymaker_cli import run
    request = tmp_path/'request.json'
    request.write_text('{}')
    calls = []
    def execute(path):
        calls.append(path)
        return dict(qualified=True, zaff_field_qualified=False)
    monkeypatch.setattr(owner, 'run_single_hole_reference_protocol', execute)
    assert run(['--zaff-single-hole-reference', str(request)]) == 0
    assert calls == [request]
    def fail(path):
        raise ValueError('electronic root search omitted a declared seed')
    monkeypatch.setattr(owner, 'run_single_hole_reference_protocol', fail)
    assert run(['--zaff-single-hole-reference', str(request)]) == 1


def test_protocol_binds_results_and_checkpoint_without_claiming_field_qualification(tmp_path, monkeypatch):
    import matrix_pyscf.reference_replay as owner
    from matrix_architect.reference_gate import run_single_hole_reference_protocol
    original = tmp_path/'original.json'
    original.write_text(json.dumps(dict(result=dict(energy_casscf_hartree=-3.))))
    output = tmp_path/'output'
    policy = dict(angles=[float(np.pi/4), float(np.pi/2), float(3*np.pi/4)], maximum_cycles=80)
    stage = dict(converged=True, orbital_gradient_norm=1.e-8,
                 endpoint_energy_change_hartree=1.e-12,
                 endpoint_force_change_hartree_per_bohr=1.e-9)
    force = dict(schema='matrix.pyscf.reference_force_precision.v1', qualified=True,
                 energy_tolerance_hartree=1.e-8, force_tolerance_hartree_per_bohr=1.e-6,
                 stages=[stage, stage])
    state = dict(schema='matrix.pyscf.single_hole_continuity.v1', qualified=True,
                 root=0, natural_occupations=[1., 2.], native_root_overlap_squared=1.,
                 pair_occupied_alpha_overlap_singular_values=[1., 1.],
                 minimum_pair_subspace_overlap=.99,
                 fixed_seed=dict(seed_energy_differences_hartree=[0., 0.],
                                 source_active_electrons=[1, 0], active_electrons=[2, 1]))
    root = dict(schema='matrix.pyscf.single_hole_multistart.v1', **policy,
                new_nuclear_geometries=0, original_energy_hartree=-3.,
                selected_energy_hartree=-3., changed=False,
                candidates=[dict(index=i, angle=a, symmetry_compatible=True,
                                 energy_hartree=-3., orbital_gradient_norm=1.e-8,
                                 native_converged=True, checkpoint_sha256='0'*64)
                            for i,a in enumerate(policy['angles'])])
    values = dict(energy_casscf_hartree=-3., reference_force_precision=force,
                  reference_state_continuity=state, reference_root_selection=root)
    calls = []
    def replay(job, out, **kwargs):
        calls.append(job)
        out.mkdir(exist_ok=True)
        (out/'result.json').write_text(json.dumps(dict(result=values)))
        (out/'reference.chk').write_bytes(b'qualified stationary determinant')
        return dict(result=values)
    monkeypatch.setattr(owner, 'replay_reference', replay)
    request = dict(schema='matrix.architect.single_hole_reference_request.v1',
        compute_host=socket.getfqdn(), processors=1, output_directory='output',
        job=dict(id='control', role='validation', source_result='original.json',
                 source_checkpoint='source.chk', single_hole_multistart=policy,
                 degenerate_fragment_reference=dict(checkpoint='fragment.chk')))
    path = tmp_path/'request.json'
    path.write_text(json.dumps(request))
    evidence = run_single_hole_reference_protocol(path)
    assert evidence['qualified'] is True
    assert evidence['zaff_field_qualified'] is False
    assert evidence['observation_role'] == 'validation'
    assert evidence['new_nuclear_geometries'] == 0
    assert len(calls) == 1
    (output/'reference.chk').write_bytes(b'a different determinant')
    with pytest.raises(ValueError, match='checkpoint or protocol request changed'):
        run_single_hole_reference_protocol(path)
    assert len(calls) == 1
