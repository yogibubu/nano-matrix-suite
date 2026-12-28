"""Two-equivalent-proton C2v explicit-Coriolis molecular qualification.

All molecular choices are input arguments. The selected pair is removed from
the perturbative rotational constants before its mixed metric is contracted
explicitly. Remaining mode pairs retain their perturbative contributions.
"""
import argparse
from copy import copy
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
import numpy as np
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_rovib.isotopic_cubic import rovibrational_kinematics_from_modes
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.rectilinear_rovibrational import rectilinear_alpha_constants,rectilinear_vibrational_metric_second
from matrix_trinity.sonic_rovibrational import rovibrational_constants_from_modal_derivatives
from matrix_trinity.contracted_coriolis import contract_modal_coriolis
from matrix_trinity.spectroscopic_inference import SelectedTransitionWorkspace,assigned_columns
from matrix_rovib.thermal_rovibrational_workflow import (
    prepare_trinity_thermal_bundle,run_thermal_rovibrational_workflow,REQUEST_SCHEMA)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('field','dipole','geometry','output','matched_lines'):
        p.add_argument('--'+name.replace('_','-'),type=Path,required=True)
    p.add_argument('--active-pair',type=int,nargs=2,required=True,help='zero-based mode indices')
    p.add_argument('--max-active-quanta',type=int,default=2)
    p.add_argument('--j-max',type=int,default=5)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--mode-irrep-bits',type=int,nargs='+',required=True,
                   help='C2v characters: A1=0, B1=1, B2=2, A2=3; dipole axes a,b,c=0,2,1')
    p.add_argument('--memory-bytes',type=int,default=1024**3)
    p.add_argument('--equilibrium-xyz',type=Path)
    p.add_argument('--rotational-data',type=Path,help='Published calculated ground vibrational correction and quartic tensor')
    p.add_argument('--herman-wallis',action='store_true',help='Leading centrifugal effective dipole from the linear rotational metric')
    p.add_argument('--computed-distortion',action='store_true',help='Quartic rotational tensor calculated from the same field')
    args=p.parse_args()
    if platform.node()!=args.compute_host: raise RuntimeError('unqualified compute host')
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    a=dict(np.load(args.field)); dp=dict(np.load(args.dipole));mol=read_gaussian_fchk(args.geometry)
    w=a['frequencies_cm'];n=len(w);i,j=args.active_pair
    bits=np.array(args.mode_irrep_bits,int)
    if bits.shape!=(n,) or np.any((bits<0)|(bits>3)):raise ValueError('one C2v irrep per mode required')
    if i==j or not 0<=min(i,j)<=max(i,j)<n:raise ValueError('two distinct retained modes required')
    masses=np.asarray(mol.masses_amu);flat=a['normal_modes'].reshape(n,-1)
    coordinates=mol.cartesian_coordinates_bohr*BOHR_TO_ANGSTROM
    if args.equilibrium_xyz is not None:
        coordinates=np.array([[float(v) for v in line.split()[1:4]]
            for line in args.equilibrium_xyz.read_text().splitlines()[2:] if line.strip()])
    if np.max(abs(flat@flat.T-np.eye(n)))>1e-7:raise ValueError('mode rounding exceeds qualified range')
    left,_,right=np.linalg.svd(flat,full_matrices=False);L=(left@right).reshape(n,-1,3)
    scale=np.linalg.norm(a['cartesian_displacement_bohr']*np.sqrt(np.repeat(masses,3))[:,None],axis=0)
    cube=a['cubic_cm']/(CM_PER_HARTREE*np.einsum('i,j,k->ijk',scale,scale,scale))
    alpha=rectilinear_alpha_constants(coordinates,masses,L,w,cube)
    metric_scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    vibrational_g2=rectilinear_vibrational_metric_second(alpha.metric_zero_cm,alpha.metric_first_cm)
    pseudopotential=-float(np.trace(alpha.metric_zero_cm[n:,n:]))/8
    np.savez_compressed(out/'vibrational_metric.npz',metric_zero_cm=alpha.metric_zero_cm,
        metric_first_cm=alpha.metric_first_cm,vibrational_second_cm=vibrational_g2,pseudopotential_cm=pseudopotential)
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),a['cubic_cm']/CM_PER_HARTREE,
        a['semidiagonal_quartic_cm']/CM_PER_HARTREE,np.diag(w/metric_scale),
        np.zeros((n,)*3),vibrational_g2/metric_scale,pseudopotential,quartic_coverage=str(a.get('quartic_coverage','semidiagonal')))
    gv=solve_sonic_gvpt2(field,max_quanta=4,max_mode_quanta=4,resonance_policy='gdv',martin_threshold_cm=1.)
    selected={k for k,s in enumerate(gv.states) if sum(s)<=args.max_active_quanta
              and all(s[m]==0 for m in range(n) if m not in (i,j))}
    while True:
        expanded=selected|{int(k) for b in gv.blocks if selected.intersection(b['indices']) for k in b['indices']}
        if expanded==selected:break
        selected=expanded
    selected=sorted(selected);lookup={old:new for new,old in enumerate(selected)}
    reduced=copy(gv);object.__setattr__(reduced,'states',tuple(gv.states[k] for k in selected))
    object.__setattr__(reduced,'deperturbed_cm',np.asarray(gv.deperturbed_cm)[selected])
    object.__setattr__(reduced,'blocks',tuple(dict(b,indices=[lookup[int(k)] for k in b['indices']])
        for b in gv.blocks if set(b['indices'])<=set(selected)))
    # A small retained metric model must not silently discard scalar partners.
    assert all(not set(b['indices']).intersection(selected) or set(b['indices'])<=set(selected) for b in gv.blocks)
    rv=rovibrational_constants_from_modal_derivatives(w,a['cubic_cm'],np.zeros((n,)*3),
        alpha.metric_zero_cm,alpha.metric_first_cm,alpha.metric_second_diagonal_cm)
    kin=rovibrational_kinematics_from_modes(coordinates,masses,L)
    rotation=np.linalg.lstsq(L.reshape(-1,3),kin.modes_principal_mw.reshape(-1,3),rcond=None)[0]
    if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-9):raise ValueError('body frame mismatch')
    prop=SonicPropertyDerivatives(dp['D1'],dp['D2'],dp['D3_repeated_model'])
    pairs=np.array([(k,l) for k in selected for l in selected],int)
    with SelectedTransitionWorkspace(gv,field,prop,cache_path=out/'selected_moments.npz') as workspace:
        orders=workspace.moments(pairs)
    M=np.sum(orders,axis=1).reshape(len(selected),len(selected),3)
    M+=np.eye(len(selected))[:,:,None]*dp['D0'][None,None,:]
    M=np.einsum('uvc,ca->auv',M,rotation)*2.541746473
    if not np.allclose(M,M.conj().swapaxes(-1,-2),atol=1e-10):raise ValueError('inconsistent endpoint dipoles')
    irreps=np.array([np.bitwise_xor.reduce(bits[np.asarray(s)%2==1],initial=0) for s in reduced.states])
    forbidden=(irreps[:,None]^irreps[None,:])[None,:,:]!=np.array([0,2,1])[:,None,None]
    forbidden_max=float(abs(M[forbidden]).max(initial=0))
    if forbidden_max>1e-7:raise ValueError('dipole body frame disagrees with supplied C2v selection rules')
    M[forbidden]=0.
    # Pair-specific perturbative counterterm, including its vacuum contribution.
    pair_alpha=np.zeros_like(rv.alpha_cm);vacuum=np.zeros(3)
    gp=np.zeros_like(rv.metric_first_cm)
    for axis in range(3):
        r=n+axis
        aa=rv.metric_first_cm[i,r,j];bb=rv.metric_first_cm[j,r,i]
        pair_alpha[i,axis]=-((aa*aa+bb*bb)*w[j]-2*aa*bb*w[i])/(2*(w[i]**2-w[j]**2))
        pair_alpha[j,axis]=-((aa*aa+bb*bb)*w[i]-2*aa*bb*w[j])/(2*(w[j]**2-w[i]**2))
        vacuum[axis]=-(aa+bb)**2/(4*(w[i]+w[j]))
        for u,v in ((i,j),(j,i)):
            gp[u,r,v]=gp[r,u,v]=rv.metric_first_cm[u,r,v]
    diabatic=rv.ground_b_cm-vacuum-np.asarray(reduced.states)@(rv.alpha_cm-pair_alpha)
    C=contract_modal_coriolis(reduced.states,gp)
    # The case has two equivalent protons; their C2 exchange parity is
    # supplied here as part of its explicit molecular benchmark declaration.
    weights=np.array([[1.,3.] if int(label).bit_count()%2==0 else [3.,1.] for label in irreps])
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (args.field,args.dipole,args.geometry,Path(__file__),out/'vibrational_metric.npz')}
    if args.equilibrium_xyz is not None:
        sources[str(args.equilibrium_xyz)]=hashlib.sha256(args.equilibrium_xyz.read_bytes()).hexdigest()
    bundle=prepare_trinity_thermal_bundle(reduced,rv,M,out/'bundle',coordinate_id='saved-normal-Eckart-principal-axes',
        field_sha256=sources,spin_weights_K_parity=weights,moment_basis='assigned_eigenstates',
        coriolis_treatment='explicit',diabatic_rotational_constants_cm=diabatic,coriolis_matrices_cm=C)
    if args.rotational_data is not None or args.computed_distortion:
        if args.rotational_data is not None and args.computed_distortion:raise ValueError('choose one rotational tensor source')
        from dataclasses import replace
        from matrix_rovib.contracted_rovib import ContractedRovibModel,ContractedVibrationalCoupling,write_contracted_rovib_model
        data=(json.loads(args.rotational_data.read_text()) if args.rotational_data is not None else
            dict(ground_vibrational_correction_MHz=((rv.equilibrium_b_cm-rv.ground_b_cm)*29979.2458).tolist(),
                quartic_tensor_abc_cm=rv.tau_cm.tolist(),source='same acquired mechanical field; no ground-constant replacement'))
        correction=np.asarray(data['ground_vibrational_correction_MHz'],float)/29979.2458
        tau=np.asarray(data['quartic_tensor_abc_cm'],float)
        if correction.shape!=(3,) or tau.shape!=(3,)*4:raise ValueError('rotational-data units/shape mismatch')
        shift=rv.equilibrium_b_cm-rv.ground_b_cm-correction
        metadata=json.loads(bundle.read_text());mp=bundle.parent/metadata['model']
        model=ContractedRovibModel.from_dict(json.loads(mp.read_text()))
        newstates=[];couplings=list(model.couplings)
        for k,state in enumerate(model.states):
            rotor=replace(state.rotor,A_MHz=state.rotor.A_MHz+shift[0]*29979.2458,
                B_MHz=state.rotor.B_MHz+shift[1]*29979.2458,C_MHz=state.rotor.C_MHz+shift[2]*29979.2458)
            newstates.append(replace(state,rotor=rotor))
            for word in np.ndindex(3,3,3,3):
                if tau[word]:couplings.append(ContractedVibrationalCoupling(k,k,float(tau[word]/4*29979.2458),
                    'published calculated quartic tensor',word))
        write_contracted_rovib_model(mp,ContractedRovibModel(tuple(newstates),tuple(couplings)))
        metadata['sha256'][metadata['model']]=hashlib.sha256(mp.read_bytes()).hexdigest()
        metadata['rotational_data']=data
        bundle.write_text(json.dumps(metadata,indent=2)+'\n')
        if args.rotational_data is not None:
            sources[str(args.rotational_data)]=hashlib.sha256(args.rotational_data.read_bytes()).hexdigest()
    if args.herman_wallis:
        from matrix_rovib.herman_wallis import leading_centrifugal_dipole
        # The virtual domain is the full GVPT2 domain, not merely the
        # retained pair. Both moment endpoints use the same assigned roots.
        allpairs=np.array([(u,v) for u in range(len(gv.states)) for v in range(len(gv.states))],int)
        first=np.concatenate((prop.first,np.eye(n)),axis=0)
        second=np.concatenate((prop.second,np.zeros((n,n,n))),axis=0)
        third=np.concatenate((prop.third,np.zeros((n,n,n,n))),axis=0)
        with SelectedTransitionWorkspace(gv,field,SonicPropertyDerivatives(first,second,third),
                cache_path=out/'HW_virtual_moments.npz') as workspace:
            allmom=np.sum(workspace.moments(allpairs),axis=1).reshape(len(gv.states),len(gv.states),3+n)
        mu=np.einsum('uvc,ca->auv',allmom[:,:,:3],rotation)*2.541746473
        mu+=np.eye(len(gv.states))[None,:,:]*(rotation.T@dp['D0']*2.541746473)[:,None,None]
        Q=allmom[:,:,3:]
        vertices=.5*np.einsum('abi,uvi->abuv',rv.metric_first_cm[n:,n:,:],Q)
        left,right,hw=leading_centrifugal_dipole(gv.energies_cm,mu,vertices,selected)
        U=assigned_columns(reduced)
        left=U[None,None,None,:,:]@left@U.conj().T[None,None,None,:,:]
        right=U[None,None,None,:,:]@right@U.conj().T[None,None,None,:,:]
        metadata=json.loads(bundle.read_text());momentfile=bundle.parent/metadata['moments']
        with np.load(momentfile) as source:stored={key:source[key] for key in source.files}
        stored.update(herman_wallis_left_debye=left,herman_wallis_right_debye=right)
        np.savez_compressed(momentfile,**stored)
        metadata['sha256'][metadata['moments']]=hashlib.sha256(momentfile.read_bytes()).hexdigest()
        metadata['herman_wallis']=dict(included=True,**hw)
        bundle.write_text(json.dumps(metadata,indent=2)+'\n')
    import csv
    with args.matched_lines.open() as stream:measured=list(csv.DictReader(stream))
    zero=(0,)*n;one=list(zero);one[j]=1;two=list(zero);two[j]=2
    parents=[reduced.states.index(tuple(s)) for s in (zero,one,two)]
    comparisons=[]
    for row in measured:
        if max(int(row['lower_J']),int(row['upper_J']))>args.j_max:continue
        def selector(up,lo):
            return dict(upper_parent=up,lower_parent=lo,**{k:int(row[k]) for k in
                ('lower_J','upper_J','lower_Ka','upper_Ka','lower_Kc','upper_Kc')})
        # Protocol includes nuclear spin weights; compare to the measured raw ratio.
        comparisons.append(dict(name=str(len(comparisons)),numerator=selector(parents[2],parents[1]),
            denominator=selector(parents[1],parents[0]),observed_ratio=float(row['hot_intensity'])/float(row['cold_intensity'])))
    req=dict(schema=REQUEST_SCHEMA,bundle=str(bundle.resolve()),outdir=str((out/'thermal').resolve()),temperature_K=294.95,
        j_max=args.j_max,allowed_compute_hosts=[args.compute_host],memory_budget_bytes=args.memory_bytes,
        population_energy_source='calculated',comparisons=comparisons)
    (out/'request.json').write_text(json.dumps(req,indent=2)+'\n')
    result=run_thermal_rovibrational_workflow(req)
    report=dict(selected_states=[list(s) for s in reduced.states],active_pair=[i,j],max_active_quanta=args.max_active_quanta,
        removed_pair_alpha_cm=pair_alpha.tolist(),removed_pair_vacuum_cm=vacuum.tolist(),
        maximum_abs_Coriolis_coefficient_cm=float(abs(C).max()),
        mode_irrep_bits=bits.tolist(),maximum_symmetry_forbidden_dipole_D=forbidden_max,
        source_sha256=sources,result=result,
        vibrational_metric_second_max_cm=float(abs(vibrational_g2).max()),
        vibrational_kinetic_model='Complete quadratic Eckart J=0 metric with reference pseudopotential',
        scope='Two-equivalent-proton benchmark with explicit exchange parities. Selected active-pair Coriolis only; other mode pairs remain VPT2. Scalar polyad partners are closed. Published calculated rotational terms and leading centrifugal Herman-Wallis corrections are included only when their respective options are supplied. Compare active-quanta and virtual-domain expansions before accepting molecular predictions.')
    (out/'qualification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(states=len(selected),comparisons=result['comparisons']),indent=2))


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
