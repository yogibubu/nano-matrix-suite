"""Complete one frozen minimum SAM field on the verified Mac Studio.

Uses the existing SMITH/GF owners and original analytic PES, with declared
local LAM covectors held fixed. No electronic or angular DVR acquisition.
For n modes: at most 4*n+3 Cartesian packets, including two held-out checks.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import sysconfig
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    job=root/'molecular'
    for path in sorted((job/'coordinate_owner/packages').glob('*/src')):
        sys.path.insert(0,str(path))
    sys.path.insert(0,str(job/'runtime'))
    os.environ.setdefault('OMP_NUM_THREADS','2')
    os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
    import numpy as np
    import matrix_chem
    build=job/'runtime/native_build';build.mkdir(exist_ok=True)
    source=job/'coordinate_owner/packages/matrix-chem/src/matrix_chem'
    target=build/('_chem_native'+sysconfig.get_config_var('EXT_SUFFIX'))
    compilation_identity=dict(source_sha256={name:digest(source/name) for name in ('_chem_native.cpp','_smith_primitive_native.hpp')},
                               python=sys.version,numpy=np.__version__)
    stamp=build/'identity.json'
    if not target.exists() or not stamp.exists() or json.loads(stamp.read_text())!=compilation_identity:
        command=['c++','-O2','-std=c++17','-shared','-undefined','dynamic_lookup','-pthread',
                 '-I'+sysconfig.get_path('include'),'-I'+np.get_include(),'-I'+str(source),
                 str(source/'_chem_native.cpp'),'-o',str(target)]
        with (build/'build.log').open('w') as stream:
            subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
        stamp.write_text(json.dumps(compilation_identity,indent=2)+'\n')
    spec=importlib.util.spec_from_file_location('matrix_chem._chem_native',target)
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    sys.modules[spec.name]=native;matrix_chem._chem_native=native
    import matrix_chem.primitive_coordinates as primitives
    primitives._chem_native=native
    import matrix_zaff
    matrix_zaff.__path__.insert(0,str(job/'runtime/zaff_geometry'))
    from acquire_oh_ch3oh_internal_fields import NativeInverse,save
    from qualify_oh_ch3oh_stationary import Surface,grad,hess,MASS
    from oh_ch3oh_periodic_geometry import internal_section
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_smith.models import FrozenGIC
    from matrix_smith.symmetrization import _conditioned_residual_primitive_order
    from dataclasses import replace
    from matrix_gf.local_lam import acquire_conditional_internal_field
    from scipy.linalg import eigh
    packet=np.load(job/'input/RC_hessian.npz')
    xyz=packet['xyz_A'];g=packet['gradient_hartree_per_A'];h=packet['hessian_hartree_per_A2']
    definition=read_gic_definition_from_xyzin(job/'input/RC.xyzin')
    # Reuse SMITH's existing rank-revealing completion on the complete frozen
    # primitive pool. The archived greedy selection is full rank only in an
    # extremely narrow neighbourhood of this nearly planar complex.
    chosen=_conditioned_residual_primitive_order(tuple(definition.primitives),coords=xyz,
        selected_prefix=(),basis=[],count=definition.target_rank,
        rank_tolerance=1e-9)[:definition.target_rank]
    if len(chosen)!=definition.target_rank:
        raise ValueError('frozen internal pool cannot supply the required rank')
    definition=replace(definition,gics=tuple(FrozenGIC(f'GIC{i+1:03d}',p.name,p.family,'A',
        p.identifier,p.gaussian_expression(),((p.identifier,1.),)) for i,p in enumerate(chosen)))
    rotors=[json.loads((job/'input'/name).read_text())['rotor'] for name in (
        'RC_CO_profile_definition.json','RC_OH_profile_definition.json')]
    sam,stiffness,_=internal_section(definition,xyz,MASS,g,h,rotors,None)
    frequencies=np.sqrt(stiffness)*5140.4871437158*.529177210903
    n=len(frequencies);maximum_packets=4*n+3
    scale=5140.4871437158**2*.529177210903**2/219474.6313705
    displacement=sam*np.sqrt(scale/frequencies)[None,:]
    out=job/'output/RC_conditioned_local_LAM_SAM';out.mkdir(parents=True,exist_ok=True)
    identity=dict(driver_sha256=digest(__file__),definition_sha256=digest(job/'input/RC.xyzin'),
        hessian_sha256=digest(job/'input/RC_hessian.npz'),
        scalar_source_sha256=digest(job/'runtime/CH5O2_VBMM_2023.checked.f'),
        native_source=compilation_identity,rotors=rotors,dimension=n,
        maximum_cartesian_packets=maximum_packets,source='original analytic PES; no new electronic jobs',
        coordinate_system='frozen automatic ESALC-I, two geometric local LAM constraints',
        selected_primitives=[p.identifier for p in chosen],
        selection_owner='matrix_smith.symmetrization._conditioned_residual_primitive_order',
        angular_DVR_observations=0)
    if (out/'identity.json').exists() and json.loads((out/'identity.json').read_text())!=identity:
        raise RuntimeError('input identity changed; preserve original checkpoint')
    save(out/'identity.json',identity)
    geometry=NativeInverse(definition,xyz,MASS,displacement,out/'geometry')
    # Certify the full fixed acquisition stencil before evaluating the PES.
    # These are geometry-only solves, without electronic or DVR observations.
    for step in (.04,.06):
        for direction in np.eye(n)*step:
            geometry(direction);geometry(-direction)
    pes=Surface(job/'runtime/energy.dylib')
    old=json.loads((job/'input/RC.json').read_text())
    if abs(pes(xyz)-old['energy_hartree'])>1e-9:
        raise RuntimeError('cross-host scalar source energy differs')
    probe=np.linspace(-.018,.021,n)
    _,first,second=geometry(probe)
    estimates=[]
    for step in (1e-4,5e-5):
        vectors=np.eye(n)*step
        a=np.column_stack([(geometry(probe+v)[0]-geometry(probe-v)[0]).ravel()/(2*step) for v in vectors])
        b=np.stack([(geometry(probe+v)[1]-geometry(probe-v)[1])/(2*step) for v in vectors],axis=-1)
        estimates.append((a,b))
    first_error=float(np.max(abs((4*estimates[1][0]-estimates[0][0])/3-first)))
    second_error=float(np.max(abs((4*estimates[1][1]-estimates[0][1])/3-second)))
    save(out/'geometry_control.json',dict(first_error_A=first_error,second_error_A=second_error,
        qualified=first_error<1e-6 and second_error<1e-5))
    if first_error>=1e-6 or second_error>=1e-5:
        raise RuntimeError('conditional internal geometry chain rule not qualified')
    cache=out/'cartesian_packets';cache.mkdir(exist_ok=True)
    def cartesian_jet(x):
        target=cache/(hashlib.sha256(x.tobytes()).hexdigest()+'.npz')
        if target.exists():
            data=np.load(target);return float(data['energy']),data['gradient'],data['hessian']
        if len(list(cache.glob('*.npz')))>=maximum_packets:
            raise RuntimeError('frozen Cartesian packet budget exhausted')
        scalar=lambda y:pes(y.reshape(xyz.shape))
        vector=x.ravel()
        gradient=(4*grad(scalar,vector,.0002)-grad(scalar,vector,.0004))/3
        hessian=(4*hess(scalar,vector,.002)-hess(scalar,vector,.004))/3
        energy=scalar(vector)
        np.savez_compressed(target,energy=energy,gradient=gradient,hessian=hessian)
        print('Cartesian packet',len(list(cache.glob('*.npz'))),'of',maximum_packets,flush=True)
        return energy,gradient,hessian
    start=time.monotonic()
    destination=out/'field.npz'
    if not destination.exists():
        field=acquire_conditional_internal_field(cartesian_jet,geometry,n,MASS)
        np.savez_compressed(destination,**field,xyz=xyz,masses=MASS,
                            frequencies_cm=frequencies,displacements_angstrom=displacement)
    field=dict(np.load(destination))
    errors=[]
    for sign in (-1,1):
        q=sign*np.linspace(-.019,.023,n)
        x,a,b=geometry(q);energy,gradient,hessian=cartesian_jet(x)
        f=a.T@hessian@a+np.einsum('i,iab->ab',gradient,b)
        predicted=field['hessian']+np.einsum('abi,i->ab',field['cubic'],q)+.5*np.einsum('abij,i,j->ab',field['quartic'],q,q)
        errors.append(float(np.max(abs(f-predicted)))*219474.6313705)
    root_metric=np.linalg.cholesky(field['G'])
    frequencies_reconstructed=np.sqrt(eigh(root_metric.T@field['hessian']@root_metric,eigvals_only=True))*5140.4871437158
    harmonic_error=float(max(abs(frequencies_reconstructed-frequencies)))
    qualified=bool(harmonic_error<.1 and max(errors)<10)
    save(out/'qualification.json',dict(qualified=qualified,dimension=n,held_out_force_errors_cm=errors,
        harmonic_frequency_error_cm=harmonic_error,maximum_packets=maximum_packets,
        packets=len(list(cache.glob('*.npz'))),elapsed_s=time.monotonic()-start,
        field_sha256=digest(destination),new_electronic_jobs=0,new_DVR_observations=0,
        scope='local conditional SAM field; four-distinct quartics remain the declared model closure'))
    print('COMPLEX FIELD COMPLETE',qualified,'harmonic error',harmonic_error,'held-out force errors',errors,flush=True)


if __name__=='__main__':
    main()
