"""KEYMAKER preflight for same-geometry single-hole electronic references."""
from pathlib import Path
import hashlib
import json
import socket


def run_single_hole_reference_protocol(request_path):
    """Delegate orbital searches and force qualification to the electronic owner.

    This endpoint never fits a field, changes observation roles, creates a
    nuclear geometry, or authorizes capture. The usual complete-field E/G
    qualification remains required for every downstream ZAFF evaluator.
    """
    from matrix_pyscf.reference_replay import replay_reference
    from matrix_pyscf.reference_precision import verify_reference_force_precision
    from matrix_pyscf.single_hole_reference import verify_single_hole_continuity
    from matrix_pyscf.single_hole_multistart import (
        require_single_hole_search, verify_single_hole_root_selection)
    source = Path(request_path).resolve()
    raw = source.read_bytes()
    request = json.loads(raw)
    if request.get('schema') != 'matrix.architect.single_hole_reference_request.v1':
        raise ValueError('unsupported electronic reference request')
    if socket.getfqdn().lower() != request['compute_host'].lower():
        raise ValueError('electronic qualification requires its verified declared compute host')
    job = dict(request['job'])
    if (job.get('role') not in ('retained', 'validation')
            or not job.get('id') or not job.get('degenerate_fragment_reference')):
        raise ValueError('fixed retained/validation role and declared degenerate fragment required')
    require_single_hole_search(job.get('single_hole_multistart'))
    def resolve(value):
        path = Path(value)
        return path if path.is_absolute() else source.parent/path
    for key in ('source_result', 'source_checkpoint'):
        job[key] = str(resolve(job[key]))
    job['degenerate_fragment_reference'] = dict(job['degenerate_fragment_reference'])
    job['degenerate_fragment_reference']['checkpoint'] = str(
        resolve(job['degenerate_fragment_reference']['checkpoint']))
    out = resolve(request['output_directory'])
    binding = out/'protocol_request.json'
    if binding.exists() and binding.read_bytes() != raw:
        raise ValueError('do not overwrite a different electronic reference protocol request')
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    prior = out/'protocol_result.json'
    if prior.exists():
        previous = json.loads(prior.read_text())
        if (previous.get('request_sha256') != hashlib.sha256(raw).hexdigest()
                or previous.get('electronic_result_sha256') != sha(out/'result.json')
                or previous.get('checkpoint_sha256') != sha(out/'reference.chk')):
            raise ValueError('qualified electronic packet, checkpoint or protocol request changed')
    processors = request.get('processors', 1)
    if type(processors) is not int or processors < 1:
        raise ValueError('a positive integer processor count is required')
    result = replay_reference(job, out, compute_host=request['compute_host'],
                              processors=processors)
    values = result['result']
    verify_reference_force_precision(values['reference_force_precision'])
    verify_single_hole_continuity(values['reference_state_continuity'])
    original = json.loads(Path(job['source_result']).read_text())
    verify_single_hole_root_selection(values['reference_root_selection'],
        job['single_hole_multistart'], endpoint_energy=values['energy_casscf_hartree'],
        source_energy=original['result']['energy_casscf_hartree'])
    binding.write_bytes(raw)
    evidence = dict(schema='matrix.architect.single_hole_reference_result.v1',
        protocol_id='zaff-single-hole-reference.v1', qualified=True,
        configuration_id=job['id'], observation_role=job['role'],
        request_sha256=hashlib.sha256(raw).hexdigest(),
        electronic_result_sha256=sha(out/'result.json'),
        checkpoint_sha256=sha(out/'reference.chk'),
        new_nuclear_geometries=0, zaff_field_qualified=False)
    (out/'protocol_result.json').write_text(json.dumps(evidence, indent=2)+'\n')
    return evidence
