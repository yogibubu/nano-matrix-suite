"""Keymaker preparation of the rigid metal/ligand ZAFF workflow."""
from copy import deepcopy
import hashlib
import json
from matrix_zaff.metal_contact import validate_metal_contacts
from matrix_zaff.gupta import validate_gupta_clusters

PROTOCOL_ID = 'field.metal_cluster_adsorption.v1'


def prepare_metal_cluster_adsorption(model, reference_geometry_angstrom):
    """Return an exact MM exploration plan; never launch electronic work."""
    import numpy as np
    from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime
    validate_gupta_clusters(model)
    records = validate_metal_contacts(model)
    if not records:
        raise ValueError('metal adsorption requires a complete compiled force field')
    xyz = np.asarray(reference_geometry_angstrom,dtype=float)
    if xyz.shape != (len(model['atoms']),3) or not np.isfinite(xyz).all():
        raise ValueError('invalid metal adsorption reference geometry')
    preflight = ZaffSeedDynamicsRuntime(model).evaluate(xyz)
    if not np.isfinite(preflight.energy_hartree) or not np.isfinite(preflight.gradient_hartree_per_bohr).all():
        raise ValueError('metal field preflight failed')
    canonical = json.dumps(model,sort_keys=True,separators=(',',':')).encode()
    return dict(schema='matrix.keymaker.metal_cluster_adsorption_plan.v1',protocol_id=PROTOCOL_ID,
        model_sha256=hashlib.sha256(canonical).hexdigest(),runtime_model=deepcopy(model),
        reference_geometry_angstrom=xyz.tolist(),
        allowed_compute_hosts=['oracle.sns.it','Mac-2.homenet.telecomitalia.it'],
        verify_host_identity_before_launch=True,
        coordinate_policy=dict(metal='RIGID_CORE',ligand='RIGID_INTERNAL_GEOMETRY',
            active='LIGAND_SE3_POSE',site_families=['vertex','face','edge'],
            orientation_families=['N_BOUND','RING_NORMAL'],collision_filter='POSITIVE_SHORT_RANGE_WALL'),
        mm_stages=['SENTINEL-basin-definition','ZAFF-fast-GA',
            'CYPHER-reduction-and-medoid-selection','exact-equivalent-geometry-deduplication'],
        score='ONE_IMMUTABLE_GUPTA_ZAFF_CAPPELLI_FIELD',
        derivatives=['energy_hartree','gradient_hartree_per_bohr','hessian_vector_hartree_per_bohr2'],
        electronic_refinement=dict(authorized=False,launch=False,
            stages=['xTB-medoid-optimization','ORACLE-GDV32-L0-single-point',
                    'ORACLE-GDV32-L0-optimization-and-Hessian'],
            policy='EXPLICIT_NEW_ELECTRONIC_AUTHORIZATION_AND_QUALIFIED_RUNTIME_REQUIRED'),
        required_gates=['host_identity','parameter_and_geometry_hashes','no_double_counting',
            'charge_conservation','positive_static_response','energy_gradient_Hv_parity',
            'N_bound_target_tolerances','monotone_compressed_branches','single_flat_minimum'],
        downstream_consumers=['LINK','TRINITY','SENTINEL','KINETICS'],
        optical_policy='RETAIN_PUBLISHED_DYNAMIC_MODEL_AND_REFERENCE_SPECTRA')


def run_metal_cluster_adsorption_request(request):
    """Prepare the registered request using the existing immutable field owner."""
    from pathlib import Path
    if isinstance(request, (str, Path)):
        request = json.loads(Path(request).read_text())
    if not isinstance(request, dict) or request.get("schema") != "matrix.architect.metal_cluster_adsorption_request.v1":
        raise ValueError("a versioned metal-cluster adsorption request is required")
    return prepare_metal_cluster_adsorption(request["model"], request["reference_geometry_angstrom"])
