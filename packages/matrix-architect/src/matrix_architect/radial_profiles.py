"""KeyMaker's frozen derivative-to-inverse-distance XH construction."""
from pathlib import Path
import json
from matrix_core.protocol_library import load_keymaker_protocol_library
from matrix_zaff.radial_from_jet import profile_from_derivatives,PROTOCOL_ID

REQUEST_SCHEMA='matrix.architect.radial_morse_depth_request.v1'
RESULT_SCHEMA='matrix.architect.radial_morse_depth_result.v1'


def run_radial_profile_protocol(request):
    path=Path(request) if isinstance(request,(str,Path)) else None
    p=json.loads(path.read_text()) if path else dict(request)
    if p.get('schema')!=REQUEST_SCHEMA or set(p)-{'schema','source_sha256','reference_sha256','profiles','output_path'}:
        raise ValueError('A frozen radial derivative request is required; fitted energies or a chosen De are not inputs')
    for key in ('source_sha256','reference_sha256'):
        value=p.get(key,'')
        if len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Source and reference SHA-256 fingerprints are mandatory')
    owner=load_keymaker_protocol_library().resolve_action('prediction_assignment','architect.xh_inverse_distance')
    if owner.protocol_id!=PROTOCOL_ID or (owner.owner_api,owner.action)!=('matrix_architect.radial_profiles','run_radial_profile_protocol'):
        raise ValueError('The frozen XH radial owner differs')
    profiles={}
    for entry in p['profiles']:
        if set(entry)!={'coordinate','equilibrium_distance','second','third','fourth','coordinate_unit'}:
            raise ValueError('Supply only the individual distance and derivatives 2/3/4')
        name=entry['coordinate']
        if not name or name in profiles: raise ValueError('Individual XH coordinates must be unique')
        profile=profile_from_derivatives(**{k:v for k,v in entry.items() if k!='coordinate'})
        profiles[name]=profile.to_dict()
    if not profiles:raise ValueError('No radial derivatives supplied')
    result=dict(schema=RESULT_SCHEMA,protocol_id=PROTOCOL_ID,protocol_sha256=owner.sha256,
        source_sha256=p['source_sha256'],reference_sha256=p['reference_sha256'],
        status='qualified_analytic_radial_model',profiles=profiles,
        additional_electronic_points=0,radial_fit_points=0,experimental_data_used=False)
    if p.get('output_path'):
        output=Path(p['output_path'])
        if path and not output.is_absolute():output=path.parent/output
        output.parent.mkdir(parents=True,exist_ok=True)
        temporary=output.with_name(output.name+'.tmp')
        temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(output)
    return result
