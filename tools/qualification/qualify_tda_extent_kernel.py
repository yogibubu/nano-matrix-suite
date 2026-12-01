#!/usr/bin/env python3
"""Experimental covariant spatial damping of Ohno K, with no backend ERIs."""
from dataclasses import replace
import argparse,json,platform,time
import qualify_tda_extent_correction as source
import qualify_tda_frozen_validation as classifier
from matrix_gfn2 import ImportedTDAOperator
from scipy.sparse.linalg import LinearOperator,eigsh
q,np=source.q,source.np
OUT=q.ROOT/'docs/reports/tda_extent_kernel_20261022'


def size_operator(ref,co,cv):
    center=-np.einsum('mi,dmn,ni->d',co,ref.dipole_ao,co,optimize=True)/co.shape[1]
    centered=(ref.radial_second_moment_ao+2*np.einsum('d,dmn->mn',center,ref.dipole_ao)
              +(center@center)*ref.overlap)
    oo=co.T@centered@co;vv=cv.T@centered@cv
    return center,float(np.linalg.eigvalsh(oo)[-1]),(vv+vv.T)/2


def calculate(system):
    q.lib.num_threads(8);old,ref,baseline=source.load(system)
    protocol=json.loads((OUT/'protocol.json').read_text());dest=OUT/system;dest.mkdir(parents=True,exist_ok=True)
    def stage(value):q.write_json(dest/'status.json',dict(stage=value))
    stage('ground-state extent operator')
    op=ImportedTDAOperator(ref,parameters=baseline.parameters,selection=baseline.selection)
    co=ref.coefficients[:,op.occupied];cv=op.virtual_coefficients
    center,q0,Q=size_operator(ref,co,cv);values,rotation=np.linalg.eigh(Q)
    if q0<=0 or values[0]<-1e-8:raise RuntimeError('Invalid centered extent operator')
    offset=np.array([1.3,-2.1,.7])
    shifted=replace(ref,dipole_ao=ref.dipole_ao+offset[:,None,None]*ref.overlap,
        radial_second_moment_ao=ref.radial_second_moment_ao+2*np.einsum('d,dmn->mn',offset,ref.dipole_ao)+(offset@offset)*ref.overlap)
    _,shift_q0,shift_Q=size_operator(shifted,co,cv)
    origin_error=float(max(abs(q0-shift_q0),np.max(np.abs(Q-shift_Q))))
    if origin_error>1e-7:raise RuntimeError('Centered operator origin invariance failed')
    original=op._screened_qvv.copy();x0=baseline.amplitudes;e0=baseline.excitation_energies_hartree
    mol=q.gto.M(atom=[(int(z),xyz) for z,xyz in zip(ref.atomic_numbers,ref.coordinates_bohr)],basis=old['basis'],cart=True,unit='Bohr',verbose=0)
    mu=np.einsum('mi,dmn,na->dia',co,ref.dipole_ao,cv,optimize=True).reshape(3,-1)
    record=dict(system=system,ground_reference=ref.model_id,center_bohr=center.tolist(),occupied_extent_bound_bohr2=q0,
        virtual_extent_eigenvalues_bohr2=values.tolist(),origin_invariance_error_bohr2=origin_error,
        baseline_assignments=old['assignments'],trials=[],protocol=protocol)
    random=np.random.default_rng(73).normal(size=(op.dimension,2))
    for beta in protocol['betas']:
        stage(f'beta={beta:g}');started=time.monotonic()
        if beta==0:
            F=np.eye(len(values));energy=e0;vectors=x0.T;residual=np.array(old['selected']['residuals_hartree'])
        else:
            # Each vertex carries a fourth-root damping, so a diagonal
            # diffuse-particle attraction decays as 1/radius, not 1/radius^2.
            factors=(1+beta*np.maximum(values/q0-1,0))**-.25
            F=(rotation*factors)@rotation.T
            op._screened_qvv=np.array([F@v@F for v in original])
            linear=LinearOperator((op.dimension,op.dimension),matvec=op.apply,matmat=op.apply_block,dtype=float)
            energy,vectors=eigsh(linear,k=protocol['roots'],which='SA',ncv=128,tol=1e-10,maxiter=2000,v0=np.random.default_rng(0).normal(size=op.dimension))
            order=energy.argsort();energy=energy[order];vectors=vectors[:,order]
            residual=np.linalg.norm(op.apply_block(vectors)-vectors*energy,axis=0)
        if max(residual)>protocol['max_residual_hartree']:raise RuntimeError('Kernel response unconverged')
        applied=op.apply_block(random)
        symmetry_error=float(abs(random[:,0]@applied[:,1]-random[:,1]@applied[:,0])/max(1.,np.linalg.norm(random[:,0])*np.linalg.norm(random[:,1])))
        if symmetry_error>1e-10:raise RuntimeError('Kernel is not symmetric')
        matches=q.assignment(vectors.T,x0,energy*q.EV,e0*q.EV)
        dipoles=np.sqrt(2)*vectors.T@mu.T
        strengths=(2/3)*np.maximum(energy,0)*np.sum(dipoles**2,axis=1)
        targets=[{k:v for k,v in target.items() if k not in ('reference_root','eligible_roots','resolved','descriptor','symmetry')} for target in old['assignments']]
        assignments,descriptors,symmetry=classifier.assign_targets(mol,ref,vectors.T,targets)
        trial=dict(beta=beta,roots_ev=(energy*q.EV).tolist(),oscillator_strengths=strengths.tolist(),
            max_residual_hartree=float(max(residual)),symmetry_bilinear_error=symmetry_error,
            matched_to_original=matches,assignments=assignments,descriptors=descriptors,
            filter_eigenvalue_range=[float(np.linalg.eigvalsh(F)[0]),float(np.linalg.eigvalsh(F)[-1])],seconds=time.monotonic()-started)
        record['trials'].append(trial)
        np.savez_compressed(dest/f'beta_{beta:g}.npz',amplitudes=vectors.T,energies_hartree=energy,oscillator_strengths=strengths,filter=F)
        q.write_json(dest/'partial.json',record)
    q.write_json(dest/'result.json',record);stage('complete')

if __name__=='__main__':
    if not platform.node().startswith('oracle'):raise SystemExit('Run on Oracle')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--system',required=True);args=parser.parse_args();calculate(args.system)
