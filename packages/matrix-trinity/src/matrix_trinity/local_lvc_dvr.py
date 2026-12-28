"""Local quadratic fields in one promoted coordinate and its full SAM space.

The initial transverse minimum defines an affine local reaction path. The
associated shear is applied to potential, force, metric and electronic/optical
operators together. Its mixed kinetic terms remain explicit.
"""
import hashlib
import numpy as np
from scipy.linalg import null_space
from .common_quadratic_correlation import _oscillators


def coordinate_direction_in_reference(coordinate_map_bohr,direction_mass_weighted,masses_amu):
    mapping=np.asarray(coordinate_map_bohr,float)
    masses=np.asarray(masses_amu,float)
    direction=np.asarray(direction_mass_weighted,float).reshape(-1)
    if (mapping.ndim!=2 or mapping.shape[0]!=3*len(masses) or direction.shape!=(mapping.shape[0],)
            or not all(np.isfinite(a).all() for a in (mapping,masses,direction)) or np.any(masses<=0)):
        raise ValueError('identified Cartesian map, isotope masses and mass-weighted direction required')
    cartesian=direction/np.sqrt(np.repeat(masses,3))/.529177210903
    projected=np.linalg.lstsq(mapping,cartesian,rcond=None)[0]
    error=float(np.linalg.norm(mapping@projected-cartesian)/np.linalg.norm(cartesian))
    if error>1e-8:raise ValueError('promoted direction is outside the complete reference vibrational space')
    return projected,dict(relative_span_residual=error,coordinate_units='angstrom sqrt(amu)',
        reference_units='dimensionless oscillator coordinates')


def partition_local_quadratic_fields(initial,final,*,reference_lengths_angstrom_sqrt_amu,
        active_direction_in_mass_frame,linear_electronic_couplings_cm,optical_derivatives_au,
        coordinate_basis_id):
    """Return old dimensionless coordinates = M @ (Q, dimensionless SAM).

    The potential along Q is replaced by its separately qualified DVR owner.
    All remaining linear, quadratic, kinetic and mixed terms stay in this
    packet. In particular, relaxing the S0 transverse potential creates mixed
    kinetic terms; a factorized initial trace cannot silently drop them.
    """
    states=(initial,)+tuple(final)
    length=np.asarray(reference_lengths_angstrom_sqrt_amu,float)
    a=np.asarray(active_direction_in_mass_frame,float)
    n=len(length);coupling=np.asarray(linear_electronic_couplings_cm,float)
    optical=np.asarray(optical_derivatives_au,float)
    if (n<2 or a.shape!=(n,) or not coordinate_basis_id or np.any(length<=0)
            or not all(np.isfinite(x).all() for x in (length,a,coupling,optical))
            or not np.isclose(a@a,1.,atol=1e-9,rtol=0)
            or coupling.shape!=(n,len(final),len(final)) or optical.shape!=(n,len(final),3)):
        raise ValueError('complete normalized promoted frame and common-gauge local operators required')
    rotation=np.column_stack([a,null_space(a[None,:])])
    physical=np.diag(1/length)@rotation
    def transform(field,matrix):
        inverse=np.linalg.inv(matrix)
        return dict(potential_cm=matrix.T@np.asarray(field['potential_cm'])@matrix,
            kinetic_cm=inverse@np.asarray(field['kinetic_cm'])@inverse.T,
            linear_cm=matrix.T@np.asarray(field['linear_cm']),constant_cm=field['constant_cm'])
    physical_states=[transform(s,physical) for s in states]
    k0=physical_states[0]['potential_cm']
    shear=np.eye(n);shear[1:,0]=-np.linalg.solve(k0[1:,1:],k0[1:,0])
    centered=transform(physical_states[0],shear)
    frequency,normal=_oscillators(centered['potential_cm'][1:,1:],centered['kinetic_cm'][1:,1:])
    scale=np.eye(n);scale[1:,1:]=normal
    mapping=physical@shear@scale
    result=[transform(s,mapping) for s in states]
    derivative=np.einsum('ki,kea->iea',mapping,optical)
    transformed_coupling=np.einsum('ki,kab->iab',mapping,coupling)
    identity=hashlib.sha256(coordinate_basis_id.encode()+mapping.astype('<f8').tobytes()).hexdigest()
    cross=float(np.max(abs(result[0]['potential_cm'][0,1:])))
    if cross>1e-7:raise ValueError('initial reaction-path transverse potential did not decouple')
    return dict(coordinate_basis_id=identity,old_dimensionless_from_promoted=mapping,
        initial=result[0],final=result[1:],frequencies_cm=frequency,
        linear_couplings_cm=transformed_coupling,optical_derivatives_au=derivative,
        initial_potential_cross_max_cm=cross,
        initial_kinetic_cross_cm=result[0]['kinetic_cm'][0,1:],
        all_mixed_quadratic_terms_retained=True,
        initial_thermal_model='coupled DVR and SAM; no factorization asserted',
        spectral_qualification=False)


def prepare_local_coupled_fields(initial_data,final_data,definition,*,electronic_origins_cm,
        state_labels,pes_model,source_coordinate_map_bohr,source_linear_couplings_cm,
        property_data,property_phases,direction_mass_weighted,source_electronic_phases,
        adiabatic_shift_states=None,minimum_force_tolerance_hartree_per_bohr=None):
    """Prepare AH/VH/AS fields, fixed vertical origins and joint DVR/SAM transport.

    Gaussian force fields are pulled back through the same frozen SMITH
    ESALC-I definition including residual-gradient curvature. Property phases
    must have been qualified by the native electronic overlap owner.
    """
    from .vibronic_gaussian import align_gaussian_vibronic_data,gaussian_force_field_in_esalc
    from .coupled_quadratic_fields import prepare_common_quadratic_operators
    from .quadratic_thermofield import diabatic_quadratic_potential
    from .coupled_optical import diabatic_ht_derivatives
    minimum_audits={}
    if pes_model=='AS':
        from .planar_reference_audit import qualify_planar_minimum
        if minimum_force_tolerance_hartree_per_bohr is None:
            raise ValueError('AS requires the declared planar-optimization force tolerance')
        selected=set(state_labels if adiabatic_shift_states is None else adiabatic_shift_states)
        for label,data in zip(state_labels,final_data):
            if label in selected:
                check=qualify_planar_minimum(data,maximum_force_hartree_per_bohr=minimum_force_tolerance_hartree_per_bohr)
                minimum_audits[label]=check
                if check['status']!='PASS':
                    raise ValueError(f'AS planar minimum is not qualified for {label}: {check}')
    initial,back,audit0=gaussian_force_field_in_esalc(initial_data,definition)
    states=[];audits=[]
    for data in final_data:
        state,_,audit=gaussian_force_field_in_esalc(align_gaussian_vibronic_data(data,initial_data),definition)
        states.append(state);audits.append(audit)
    common=prepare_common_quadratic_operators(initial,states,electronic_gaps_cm=electronic_origins_cm,
        labels=state_labels,pes_model=pes_model,adiabatic_shift_states=adiabatic_shift_states)
    mapping=back@common['dimensionless_to_esalc'];source=np.asarray(source_coordinate_map_bohr,float)
    conversion=np.linalg.lstsq(source,mapping,rcond=None)[0]
    error=float(np.linalg.norm(source@conversion-mapping)/np.linalg.norm(mapping))
    if error>1e-8:raise ValueError('NAC source and internal-coordinate fields do not span the same vibrational space')
    phases=np.asarray(source_electronic_phases,float)
    if phases.shape!=(len(state_labels),) or not np.all(abs(phases)==1):raise ValueError('qualified source electronic phases required')
    coupling=np.einsum('ki,kab,a,b->iab',conversion,np.asarray(source_linear_couplings_cm),phases,phases)
    mu=[];derivatives=[]
    for data,phase in zip(property_data,property_phases):
        if phase not in (-1,1):raise ValueError('qualified signed electronic property phase required')
        aligned=align_gaussian_vibronic_data(data,initial_data)['electronic']
        if aligned is None or aligned['electric_gradient_cartesian'] is None:
            raise ValueError('complete native HT derivatives required for every retained state')
        mu.append(phase*aligned['transition_dipole_au'])
        derivatives.append(phase*aligned['electric_gradient_cartesian']@mapping)
    mu=np.asarray(mu);derivatives=np.asarray(derivatives).transpose(2,0,1)
    ne=len(state_labels)
    if mu.shape!=(ne,3) or derivatives.shape!=(len(mapping.T),ne,3):raise ValueError('one complete optical field per state required')
    # The source matrix includes tuning slopes on its diagonal; these are
    # supplied by the AH/VH pullback, never counted as electronic couplings.
    coupling[:,np.arange(ne),np.arange(ne)]=0.
    q,curvature=diabatic_quadratic_potential(electronic_origins_cm,
        np.asarray([s['potential_cm'] for s in common['final']]),coupling)
    derivative,optical=diabatic_ht_derivatives(electronic_origins_cm,coupling,mu,derivatives)
    for i,state in enumerate(common['final']):
        state['potential_cm']=q[i]
        # Every model/control uses the same vertical origins at the shared S0
        # geometry. AH displacement constants must not shift these origins.
        state['constant_cm']=float(electronic_origins_cm[i])
    initial_mass=np.repeat(initial_data['masses_amu'],3)
    lengths=np.sqrt(np.sum(mapping*mapping*initial_mass[:,None],axis=0))*.529177210903
    direction,projection=coordinate_direction_in_reference(mapping,direction_mass_weighted,initial_data['masses_amu'])
    partition=partition_local_quadratic_fields(common['initial'],common['final'],
        reference_lengths_angstrom_sqrt_amu=lengths,active_direction_in_mass_frame=direction*lengths,
        linear_electronic_couplings_cm=coupling,optical_derivatives_au=derivative,
        coordinate_basis_id=common['coordinate_basis_id'])
    partition.update(transition_dipoles_au=mu,labels=list(state_labels),pes_model=pes_model,
        electronic_origins_cm=np.asarray(electronic_origins_cm),coordinate_map_bohr=mapping,
        source_map_relative_residual=error,initial_force_pullback=audit0,final_force_pullbacks=audits,
        direction_projection=projection,curvature_response=curvature,optical_response=optical,
        vertical_origins_fixed_at_common_geometry=True)
    partition['planar_minimum_qualification']=minimum_audits
    return partition


def contract_local_dvr_operators(partition,ground_surface,independent_surfaces,pair_model,*,
        paired_states,bounds,sine_count,quadrature_count,retained_count):
    """Single-counted linear-diabatic potentials in one owned sine DVR basis.

    Supplied analytic surfaces are already qualified against the finite QM
    acquisition. The initial eigenbasis is only a shared contraction basis;
    excited energies, mixed momenta and signed properties are projected into
    that same basis. No electronic data are acquired or interpolated here.
    """
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    from matrix_dvr.linear_diabatic_pair import LinearDiabaticPair
    ne=len(partition['final'])
    origins=np.asarray(partition['electronic_origins_cm'])
    lam=partition['linear_couplings_cm'][0]
    if paired_states is None:
        # Independent-state AS+DVR needs scalar fits only. Do not invent an
        # auxiliary pair, reorder states by energy, or drop any mixed nuclear
        # operator to obtain this exact electronic direct sum.
        if pair_model is not None or set(independent_surfaces)!=set(range(ne)) or np.any(partition['linear_couplings_cm']):
            raise ValueError('one scalar surface per uncoupled state and zero promoted electronic couplings required')
        pair_audit=dict(independent_scalar_surfaces=True,interstate_coupling=False)
    else:
        i,j=paired_states
        if i>=j or {i,j}|set(independent_surfaces)!=set(range(ne)):
            raise ValueError('every state must occur once in independent surfaces or the coupled pair')
        other=lam.copy();other[i,j]=other[j,i]=0.
        if np.max(abs(other))>1e-5:raise ValueError('other promoted-coordinate electronic couplings require a multistate potential producer')
        # The source pair is ordered by its original adiabatic energies; preserve
        # its state identity when the target MC vertical energy order is reversed.
        pair_origin=pair_model.evaluate([0.])[0]
        model=LinearDiabaticPair(pair_model,origins[[i,j]]-pair_origin,float(lam[i,j]))
        pair_audit=model.qualify()
    axis=sine_product_quadrature([bounds],[sine_count],[quadrature_count])
    q=axis['points'][:,0];v=axis['values'];d=(1j*axis['momenta'][:,0]).real
    pimag=(v.T@axis['momenta'][:,0]).imag
    if np.max(abs(pimag+pimag.T))>1e-8:raise ValueError('DVR momentum projection is not antisymmetric')
    pimag=(pimag-pimag.T)/2
    v0=ground_surface.evaluate(q)-ground_surface.evaluate([0.])[0]
    initial=.5*partition['initial']['kinetic_cm'][0,0]*(d.T@d)+v.T@(v0[:,None]*v)
    eigen,u=np.linalg.eigh(initial)
    if not 2<=retained_count<=sine_count:raise ValueError('explicit shared DVR contraction size required')
    c=u[:,:retained_count]
    potential=np.zeros((len(q),ne,ne))
    if paired_states is not None:
        pair_values=model.evaluate(q)
        potential[:,i,i]=pair_values[:,0,0]
        potential[:,j,j]=pair_values[:,1,1]
        potential[:,i,j]=potential[:,j,i]=lam[i,j]*q
    for k,surface in independent_surfaces.items():
        potential[:,k,k]=origins[k]+surface.evaluate(q)-surface.evaluate([0.])[0]
    nr=retained_count;final=np.zeros((ne*nr,ne*nr))
    for a in range(ne):
        for b in range(ne):
            value=v.T@(potential[:,a,b,None]*v)
            if a==b:value+=.5*partition['final'][a]['kinetic_cm'][0,0]*(d.T@d)
            final[a*nr:(a+1)*nr,b*nr:(b+1)*nr]=c.T@value@c
    coordinate=c.T@(v.T@(q[:,None]*v))@c
    momentum=c.T@pimag@c
    def mixed(fields):
        qterms=[];pterms=[]
        for k in range(1,len(partition['frequencies_cm'])+1):
            qterm=np.zeros((len(fields)*nr,len(fields)*nr));pterm=np.zeros_like(qterm)
            for a,state in enumerate(fields):
                qterm[a*nr:(a+1)*nr,a*nr:(a+1)*nr]=state['potential_cm'][0,k]*coordinate
                pterm[a*nr:(a+1)*nr,a*nr:(a+1)*nr]=state['kinetic_cm'][0,k]*momentum
            qterms.append(qterm);pterms.append(pterm)
        return np.asarray(qterms),np.asarray(pterms)
    qi,pi=mixed([partition['initial']]);qf,pf=mixed(partition['final'])
    mu=np.asarray(partition['transition_dipoles_au'])
    derivative=partition['optical_derivatives_au']
    dipoles=mu[:,:,None,None]*np.eye(nr)+derivative[0,:,:,None,None]*coordinate
    tuning=partition['linear_couplings_cm'][1:].copy()
    for a,state in enumerate(partition['final']):tuning[:,a,a]=state['linear_cm'][1:]
    return dict(initial=dict(frequencies_cm=partition['frequencies_cm'],
        linear_cm=partition['initial']['linear_cm'][1:],dvr_hamiltonian_cm=c.T@initial@c,
        dvr_mixed_potential_cm=qi,dvr_mixed_momentum_imag_cm=pi),
        final=dict(potential_cm=[s['potential_cm'][1:,1:] for s in partition['final']],
            kinetic_cm=[s['kinetic_cm'][1:,1:] for s in partition['final']],
            linear_couplings_cm=tuning,dvr_hamiltonian_cm=final,
            dvr_mixed_potential_cm=qf,dvr_mixed_momentum_imag_cm=pf),
        optical=dict(dvr_dipoles_au=dipoles,sam_derivatives_au=derivative[1:],representation='diabatic'),
        dvr_audit=dict(pair=pair_audit,bounds=list(bounds),sine_count=sine_count,
            quadrature_count=quadrature_count,retained_count=retained_count,
            initial_levels_cm=eigen[:retained_count],quadrature_orthogonality_error=axis['orthogonality_error'],
            remaining_spectral_basis_domain_qualification_required=True))


def vertical_gradient_dvr_partition(vertical_partition):
    """Use S0 curvatures for VG, retaining the supplied one-dimensional DVR.

    The input is a qualified VH partition at the common S0 geometry. Its
    gradients, optical operator, electronic gauge and coordinate map are kept.
    Copy the initial curvature BEFORE subtracting the retained-state response:
    copying a diabatic curvature would count its adiabatic response twice.
    The DVR producer subsequently replaces the promoted potential exactly once.
    This construction does not freeze a geometry-dependent coordinate metric.
    """
    from copy import deepcopy
    from .quadratic_thermofield import diabatic_quadratic_potential
    if vertical_partition.get('pes_model') != 'VH':
        raise ValueError('VG requires a common-geometry VH partition, not AH minima')
    packet=deepcopy(vertical_partition)
    count=len(packet['final'])
    potential=np.asarray(packet['initial']['potential_cm'],float)
    kinetic=np.asarray(packet['initial']['kinetic_cm'],float)
    if kinetic.shape!=potential.shape or not np.isfinite(kinetic).all():
        raise ValueError('complete initial curvature and kinetic metric required')
    diagonal,response=diabatic_quadratic_potential(packet['electronic_origins_cm'],
        np.repeat(potential[None],count,axis=0),packet['linear_couplings_cm'])
    for k,state in enumerate(packet['final']):
        state['potential_cm']=diagonal[k]
        state['kinetic_cm']=kinetic.copy()
    packet.update(pes_model='VG',curvature_response=response,
        vg_curvature_convention='S0 adiabatic curvature; retained-state response subtracted once',
        promoted_potential_convention='supplied qualified DVR; unchanged finite electronic acquisition')
    return packet


def harmonic_fields_from_local_partition(partition):
    """Restore all original normal coordinates for an all-harmonic control.

    No promoted coordinate is omitted or counted twice. The scalar 1x1
    coefficient factor is an algebraic identity, not a physical DVR mode.
    This inverse canonical map retains all coordinate/momentum cross terms.
    """
    matrix=np.asarray(partition['old_dimensionless_from_promoted'],float)
    inverse=np.linalg.inv(matrix);nm=len(matrix);ne=len(partition['final'])
    initial=partition['initial']
    potential=inverse.T@np.asarray(initial['potential_cm'])@inverse
    kinetic=matrix@np.asarray(initial['kinetic_cm'])@matrix.T
    frequencies=np.diag(potential)
    if (np.any(frequencies<=0)
            or not np.allclose(potential,np.diag(frequencies),atol=1e-7,rtol=0)
            or not np.allclose(kinetic,np.diag(frequencies),atol=1e-7,rtol=0)):
        raise ValueError('partition must identify the original initial normal frame')
    tuning=np.einsum('ki,kab->iab',inverse,partition['linear_couplings_cm'])
    for k,state in enumerate(partition['final']):
        tuning[:,k,k]=inverse.T@np.asarray(state['linear_cm'])
    fields=dict(initial=dict(frequencies_cm=frequencies,
        linear_cm=inverse.T@np.asarray(initial['linear_cm']),
        dvr_hamiltonian_cm=np.array([[initial['constant_cm']]]),
        dvr_mixed_potential_cm=np.zeros((nm,1,1)),
        dvr_mixed_momentum_imag_cm=np.zeros((nm,1,1))),
        final=dict(potential_cm=[inverse.T@np.asarray(s['potential_cm'])@inverse for s in partition['final']],
            kinetic_cm=[matrix@np.asarray(s['kinetic_cm'])@matrix.T for s in partition['final']],
            linear_couplings_cm=tuning,
            dvr_hamiltonian_cm=np.diag([s['constant_cm'] for s in partition['final']]),
            dvr_mixed_potential_cm=np.zeros((nm,ne,ne)),
            dvr_mixed_momentum_imag_cm=np.zeros((nm,ne,ne))),
        optical=dict(dvr_dipoles_au=np.asarray(partition['transition_dipoles_au'])[:,:,None,None],
            sam_derivatives_au=np.einsum('ki,kea->iea',inverse,partition['optical_derivatives_au']),
            representation='diabatic'))
    if partition.get('pes_model')=='VG':
        from .quadratic_thermofield import diabatic_quadratic_potential
        diagonal=np.diag(frequencies)
        expected,response=diabatic_quadratic_potential(partition['electronic_origins_cm'],
            np.repeat(diagonal[None],ne,axis=0),tuning)
        error=max(float(np.max(abs(np.asarray(fields['final']['potential_cm'])-expected))),
            float(np.max(abs(np.asarray(fields['final']['kinetic_cm'])-diagonal))))
        if error>1e-7:raise ValueError('restored VG field fails its defining S0-curvature identity')
        # Reconstruct the defining VG identity algebraically. Do not retain
        # spurious dense quadratic directions from a forward/inverse frame
        # round trip. This is not an entrywise magnitude cutoff: every NAC
        # and its complete retained-state response is kept.
        fields['final']['potential_cm']=expected
        fields['final']['kinetic_cm']=np.repeat(diagonal[None],ne,axis=0)
        fields['harmonic_reconstruction']=dict(model='VG',round_trip_error_cm=error,
            defining_initial_curvature_restored=True,retained_state_response=response)
    return fields


def align_local_initial_reference(partition,reference):
    """Transport a complete local field to an already qualified S0 frame.

    Independent eigensolves can change signs and roundoff in the same initial
    normal frame. Identify the map from the physical coordinate vectors and
    transport every potential, momentum, tuning and optical operator together.
    The promoted coordinate must be unchanged. Only after independent initial
    Hamiltonian reconstruction is passed is the supplied exact S0 reference
    pinned, allowing reuse of its identified Gibbs state and DVR gauge.
    """
    from copy import deepcopy
    source=np.asarray(partition['coordinate_map_bohr'])@np.asarray(partition['old_dimensionless_from_promoted'])
    target=np.asarray(reference['coordinate_map_bohr'])@np.asarray(reference['old_dimensionless_from_promoted'])
    if source.shape!=target.shape or partition['labels']!=reference['labels']:
        raise ValueError('matching complete local spaces and electronic labels required')
    mapping=np.linalg.lstsq(source,target,rcond=None)[0]
    residual=float(np.linalg.norm(source@mapping-target)/np.linalg.norm(target))
    if residual>1e-8:raise ValueError('initial coordinate frames span different physical spaces')
    unit=np.zeros(len(mapping));unit[0]=1.
    if np.max(abs(mapping[0]-unit))>1e-8:
        raise ValueError('reference transport would change the promoted coordinate')
    inverse=np.linalg.inv(mapping)
    def field(state):
        return dict(state,potential_cm=mapping.T@np.asarray(state['potential_cm'])@mapping,
            kinetic_cm=inverse@np.asarray(state['kinetic_cm'])@inverse.T,
            linear_cm=mapping.T@np.asarray(state['linear_cm']))
    transformed=field(partition['initial']);errors={}
    for key in ('potential_cm','kinetic_cm','linear_cm','constant_cm'):
        errors[key]=float(np.max(abs(np.asarray(transformed[key])-np.asarray(reference['initial'][key]))))
    # This is the existing local-field reconstruction tolerance, not a new
    # spectral tolerance or an adjustment of the underlying S0 Hamiltonian.
    if max(errors.values())>1e-7:
        raise ValueError('reference transport changes the initial Hamiltonian')
    output=deepcopy(partition)
    output['initial']=deepcopy(reference['initial'])
    for key in ('potential_cm','kinetic_cm','linear_cm'):
        output['initial'][key]=np.asarray(output['initial'][key],float)
    output['final']=[field(s) for s in partition['final']]
    output['linear_couplings_cm']=np.einsum('ki,kab->iab',mapping,partition['linear_couplings_cm'])
    output['optical_derivatives_au']=np.einsum('ki,kea->iea',mapping,partition['optical_derivatives_au'])
    for key in ('coordinate_basis_id','coordinate_map_bohr','old_dimensionless_from_promoted','frequencies_cm'):
        output[key]=deepcopy(reference[key])
    output['initial_kinetic_cross_cm']=np.asarray(output['initial']['kinetic_cm'])[0,1:]
    output['initial_potential_cross_max_cm']=float(np.max(abs(np.asarray(output['initial']['potential_cm'])[0,1:])))
    output['reference_transport']=dict(source_coordinate_basis_id=partition['coordinate_basis_id'],
        target_coordinate_basis_id=reference['coordinate_basis_id'],source_from_target=mapping,
        relative_physical_span_residual=residual,initial_reconstruction_errors_cm=errors,
        promoted_coordinate_unchanged=True,complete_final_and_optical_fields_transported=True,
        response_diagnostics_frame='original source common frame before reaction-path promotion')
    return output


def audit_local_sam_stability(partition,*,coordinates_bohr,masses_amu):
    """Report every residual unstable SAM direction without modifying a field.

    Plane character is a diagnostic of the Cartesian displacement, not a
    substitute for the complete molecular symmetry or a curvature repair.
    """
    xyz=np.asarray(coordinates_bohr,float);mass=np.asarray(masses_amu,float)
    center=np.average(xyz,axis=0,weights=mass)
    _,singular,frame=np.linalg.svd((xyz-center)*np.sqrt(mass)[:,None])
    if singular[-1]>1e-3*singular[0]:raise ValueError('plane-character diagnostic requires a planar reference')
    mapping=np.asarray(partition['coordinate_map_bohr'])@np.asarray(partition['old_dimensionless_from_promoted'])
    rows=[]
    for label,state in zip(partition['labels'],partition['final']):
        eigen,vectors=np.linalg.eigh(np.asarray(state['potential_cm'])[1:,1:]);unstable=[]
        for k in np.flatnonzero(eigen<=0):
            displacement=(mapping[:,1:]@vectors[:,k]).reshape(-1,3)
            denominator=np.sum(mass[:,None]*displacement**2)
            fraction=float(np.sum(mass*(displacement@frame[-1])**2)/denominator)
            unstable.append(dict(quadratic_eigenvalue_cm=float(eigen[k]),out_of_plane_mass_weighted_fraction=fraction))
        rows.append(dict(state=label,minimum_SAM_quadratic_eigenvalue_cm=float(eigen[0]),unstable_directions=unstable))
    return dict(status='PASS' if all(not r['unstable_directions'] for r in rows) else 'UNSTABLE_SAM_REQUIRES_MODEL_QUALIFICATION',
        pes_model=partition['pes_model'],states=rows,curvatures_modified=False,
        independent_adiabatic_Hessian_source_preserved=True,spectral_export_qualified=False)
