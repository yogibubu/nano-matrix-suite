"""Fail-closed qualification of unified curvilinear local/normal spectra."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

PROTOCOL_ID='trinity-local-normal-vcd.v1'
REQUEST_SCHEMA='matrix.trinity.local_normal_vcd_request.v1'


def _finite(name,value):
    a=np.asarray(value)
    if not a.size or not np.all(np.isfinite(a)):
        raise ValueError(f'{name}: finite nonempty numerical evidence is required')
    return a


def _relative(first,second):
    first,second=np.asarray(first),np.asarray(second)
    if first.shape!=second.shape:raise ValueError('Qualification controls have different shapes')
    return float(np.linalg.norm(first-second)/max(np.linalg.norm(second),1e-30))


def _region_relative(first,second):
    first,second=np.asarray(first),np.asarray(second)
    if first.shape!=second.shape:raise ValueError('Qualification controls have different shapes')
    if first.ndim<2:return _relative(first,second)
    # Every independently requested spectral region must pass, including weak
    # overtones; a strong fundamental cannot hide its relative error.
    return max(_relative(a,b) for a,b in zip(first,second))


def qualify_local_normal_vcd(evidence):
    """Compute gates from numerical evidence; missing or failed gates reject export.

    Basis controls refer to matched states or resolved polyads. Response controls
    use the same grid, broadening and Hamiltonian, without empirical rescaling.
    """
    from matrix_core.protocol_library import load_keymaker_protocol_library
    protocol=load_keymaker_protocol_library().resolve(PROTOCOL_ID)
    required=('hamiltonian_cm','vectors','energies_cm','ground_for_properties','electric_images','magnetic_images',
        'x_reference','x_retained','radial_origins_coarse','radial_origins_fine',
        'basis_origins_coarse','basis_origins_fine','basis_ir_coarse','basis_ir_fine',
        'basis_vcd_coarse','basis_vcd_fine','basis_polyad_overlap',
        'reference_electric_expected','reference_electric_actual',
        'reference_magnetic_expected','reference_magnetic_actual',
        'metric_operator_expected','metric_operator_actual',
        'harmonic_expected','harmonic_actual','response_targeted','response_independent',
        'response_independent_coarse')
    missing=set(required)-set(evidence)
    if missing:raise ValueError('Missing numerical qualification: '+', '.join(sorted(missing)))
    a={k:_finite(k,evidence[k]) for k in required};h=a['hamiltonian_cm'];v=a['vectors'];e=a['energies_cm']
    if (h.ndim!=2 or h.shape[0]!=h.shape[1] or v.ndim!=2 or len(v)!=len(h)
            or e.shape!=(v.shape[1],) or a['ground_for_properties'].shape!=(len(h),)):
        raise ValueError('Hamiltonian, eigenvectors and property ground must share one basis')
    for first,second in [('x_reference','x_retained'),('radial_origins_coarse','radial_origins_fine'),('basis_origins_coarse','basis_origins_fine'),('harmonic_expected','harmonic_actual')]:
        if a[first].shape!=a[second].shape:raise ValueError('Qualification controls have different shapes')
    if a['electric_images'].shape!=(len(h),3) or a['magnetic_images'].shape!=(len(h),3):raise ValueError('Property images and states must share one basis')
    if np.min(e)<e[0]-1e-8:raise ValueError('A root lies below the shared ground')
    r=dict(hermiticity=float(np.max(abs(h-h.T.conj()))),
        ritz_residual_cm=float(np.max(np.linalg.norm(h@v-v*e,axis=0))),
        orthonormality=float(np.max(abs(v.T.conj()@v-np.eye(len(e))))),
        ground_identity=float(np.linalg.norm(v[:,0]-a['ground_for_properties'])),
        saved_x_change=float(np.max(abs(a['x_reference']-a['x_retained']))),
        radial_change_cm=float(np.max(abs(a['radial_origins_coarse']-a['radial_origins_fine']))),
        basis_change_cm=float(np.max(abs(a['basis_origins_coarse']-a['basis_origins_fine']))),
        polyad_loss=float(1-np.min(a['basis_polyad_overlap'])),
        harmonic_change_cm=float(np.max(abs(a['harmonic_expected']-a['harmonic_actual']))),
        electric_reference_relative=_relative(a['reference_electric_actual'],a['reference_electric_expected']),
        magnetic_reference_relative=_relative(a['reference_magnetic_actual'],a['reference_magnetic_expected']),
        metric_operator_relative=_relative(a['metric_operator_actual'],a['metric_operator_expected']),
        ir_basis_relative=_region_relative(a['basis_ir_coarse'],a['basis_ir_fine']),
        vcd_basis_relative=_region_relative(a['basis_vcd_coarse'],a['basis_vcd_fine']),
        spectral_completeness_relative=_region_relative(a['response_targeted'],a['response_independent']),
        independent_response_change=_region_relative(a['response_independent_coarse'],a['response_independent']))
    limits=json.loads(next(g.split(': ',1)[1] for g in protocol.gates if g.startswith('Numerical qualification limits (fixed): ')))
    failed={k:dict(value=value,limit=limits[k]) for k,value in r.items() if value>limits[k]}
    if failed:raise ValueError('Final spectrum qualification failed: '+json.dumps(failed,sort_keys=True))
    content=sha256()
    for k in sorted(a):
        value=np.ascontiguousarray(a[k]);content.update(k.encode());content.update(str(value.shape).encode());content.update(value.dtype.str.encode());content.update(value.tobytes())
    from .gvpt2_spectroscopy import IR_TRANSITION_FACTOR
    from .chiroptical import vcd_rotatory_strength
    em=v.T.conj()@a['electric_images'];mm=v.T.conj()@a['magnetic_images'];frequency=e-e[0]
    intensity=IR_TRANSITION_FACTOR*frequency*np.sum(abs(em)**2,axis=1)
    strength=vcd_rotatory_strength(em,mm)
    bands=[[float(f),float(i),float(r)] for f,i,r in zip(frequency,intensity,strength) if f>0]
    return dict(schema='matrix.trinity.local_normal_vcd_qualification.v1',bands=bands,protocol_id=PROTOCOL_ID,protocol_sha256=protocol.sha256,
        numerical_evidence_sha256=content.hexdigest(),status='qualified',checks=r)


def run_local_normal_vcd_qualification(request):
    """KeyMaker owner: qualify actual arrays before writing a final certificate."""
    if isinstance(request,(str,Path)):request=json.loads(Path(request).read_text())
    if request.get('schema')!=REQUEST_SCHEMA:raise ValueError('Wrong VCD qualification request schema')
    path=Path(request['numerical_evidence']);raw=path.read_bytes()
    if sha256(raw).hexdigest()!=request.get('numerical_evidence_sha256'):
        raise ValueError('Numerical evidence differs from its requested fingerprint')
    with np.load(path,allow_pickle=False) as stored:
        result=qualify_local_normal_vcd({k:stored[k] for k in stored.files})
    target=Path(request['output_path']);temporary=target.with_suffix(target.suffix+'.tmp')
    temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(target)
    return result
