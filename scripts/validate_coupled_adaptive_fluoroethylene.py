"""Full J=0,1 adaptive twelve-mode CH2=CHF cycle with Cs groups.

Uses the nonpolynomial candidate checkpoint, including the acquired revDSD/3F12- dipole.
J=1 is expressed in a Cartesian rotor basis so Cs characters are diagonal.
The reduced E1 operator has character det(S) under the reflection generator.
"""
from pathlib import Path
import argparse
from dataclasses import asdict
import hashlib
import json
import time
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.sparse import block_diag,bmat,csc_matrix
from full_metric_benchmark_common import require_compute_host
from matrix_pdvci import (DressedSelectionSettings,GroupedSelectionSettings,
    ProductSymmetry,solve_grouped_selected_vci,grouped_transition_matrix)
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.herman_wallis import body_fixed_direction_cosines


class FiniteOperator:
    """Exact saved candidate ordering for the PDVCI operator protocol."""
    def __init__(self,matrix,states,modes):
        self.matrix=csc_matrix(matrix);self.states=states;self.modes=modes

    def sparse_matrix(self,states):
        if states!=self.states:raise ValueError('recorded candidate ordering required')
        return self.matrix


def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--roots',type=int,default=48);p.add_argument('--cases',nargs='+',default=['loose','medium','tight'])
    a=p.parse_args();host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    saved=np.load(a.raw);meta=json.loads(a.raw.with_suffix('.json').read_text())
    operator_hash=hashlib.sha256(a.raw.read_bytes()+a.raw.with_suffix('.json').read_bytes()).hexdigest()
    driver_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows=saved['configurations'];n=len(rows);h=saved['hamiltonian_cm']
    c=saved['coriolis_cm'];r=saved['rotational_cm'];dip=saved['dipole_debye']
    phi=body_fixed_direction_cosines(0,1)[:,0,:]
    rotor=phi.conj().T;rotor=rotor/np.linalg.norm(rotor,axis=0)[None,:]
    if np.max(abs(rotor.conj().T@rotor-np.eye(3)))>1e-12:raise ValueError('nonorthogonal Cartesian rotor')
    angular=np.array([rotor.conj().T@j@rotor for j in angular_momentum_operators(1)])
    h1=np.kron(h,np.eye(3)).astype(complex)
    h1+=np.einsum('aij,akl->ikjl',c,angular).reshape(3*n,3*n)
    h1+=np.einsum('abij,akm,bml->ikjl',r,angular,angular).reshape(3*n,3*n)
    d01=np.einsum('aij,ak->ijk',dip,phi@rotor).reshape(n,3*n)
    h1=np.real_if_close(h1);d01=np.real_if_close(d01)
    if np.max(abs(saved['overlap']-np.eye(n)))>1e-10:raise ValueError('orthonormal candidate overlap required')
    if np.max(abs(h1-h1.conj().T))>1e-9:raise ValueError('coupled Hamiltonian not Hermitian')
    fullh=block_diag((h,h1),format='csc');fulld=bmat([[None,csc_matrix(d01)],[csc_matrix(d01.conj().T),None]],format='csc')
    states=tuple(tuple(map(int,row))+(0,) for row in rows)+tuple(
        tuple(map(int,row))+(k+1,) for row in rows for k in range(3))
    vibrations=rows.shape[1]
    modes=tuple(object() for _ in range(vibrations+1));hop=FiniteOperator(fullh,states,modes);dop=FiniteOperator(fulld,states,modes)
    axial=np.array(meta['axial_characters'])
    if 'block_reflection_characters' in meta:
        characters=meta['block_reflection_characters']
        if len(characters)!=vibrations:raise ValueError('block symmetry table dimension mismatch')
        tables=tuple(tuple((int(value),) for value in block) for block in characters)
        if 'normal_parents' not in saved:raise ValueError('contracted blocks require saved normal parents')
        seed_mask=np.sum(saved['normal_parents'],axis=1)<=2
    else:
        mode=np.array(meta['mode_characters'])
        tables=tuple(tuple(tuple(int(s)**level for s in mode[:,i]) for level in range(int(rows[:,i].max())+1)) for i in range(vibrations))
        seed_mask=np.sum(rows,axis=1)<=2
    tables+=(tuple([(1,)]+[tuple(map(int,axial[:,k])) for k in range(3)]),)
    symmetry=ProductSymmetry(tables,((-1,),),hamiltonian_tolerance_cm=1e-8,property_tolerance=1e-10)
    # Check the rotor representation and the single total E1 character, rather
    # than trusting labels inferred only from Cartesian names.
    _,hres=symmetry.project(fullh,symmetry.labels(states))
    _,dres=symmetry.project(fulld,symmetry.labels(states),(-1,),property_component=True)
    el,ul=eigh(h,subset_by_index=(0,a.roots-1));eu,uu=eigh(h1,subset_by_index=(0,a.roots-1))
    order=np.argsort(np.r_[el,eu])[:a.roots];exact_e=np.r_[el,eu][order]
    exact_u=np.zeros((4*n,a.roots),complex)
    for column,index in enumerate(order):
        if index<a.roots:exact_u[:n,column]=ul[:,index]
        else:exact_u[n:,column]=uu[:,index-a.roots]
    exact_d=exact_u.conj().T@(fulld@exact_u);strength=abs(exact_d[0])**2
    lines=np.flatnonzero(strength>1e-10)
    initial=tuple(states[i] for i in np.flatnonzero(seed_mask))+tuple(
        states[n+3*i+k] for i in np.flatnonzero(seed_mask) for k in range(3))
    name=a.raw.stem.removesuffix('_raw')+'_coupled'
    if a.roots>n:raise ValueError('roots exceed finite candidate count')
    report=dict(host=host,source_hash=str(saved['field_sha256']),operator_sha256=operator_hash,
        driver_sha256=driver_hash,vibrational_candidates=n,
        coupled_candidates=4*n,roots=a.roots,initial_size=len(initial),reference_symmetry_residuals=dict(H_cm=hres,D_D=dres),
        reference_energies_cm=(exact_e-exact_e[0]).tolist(),reference_line_indices=lines.tolist(),
        reference_strengths_D2=strength[lines].tolist(),cases=[],
        method='complete J=0,1 product blocks; existing grouped PDVCI, Cs symmetry groups, common canonical Hamiltonian/dipole dressing; exact independent full-candidate reference')
    thresholds=dict(loose=(1e-2,1e-5,1e-7),medium=(1e-4,1e-7,1e-9),tight=(1e-6,1e-9,1e-11))
    for case in a.cases:
        path=a.output/(name+'_'+case+'.json')
        if path.exists():
            row=json.loads(path.read_text())
            if row['source_hash']!=report['source_hash'] or row['roots']!=a.roots:raise ValueError('checkpoint mismatch')
            if row.get('operator_sha256')!=operator_hash or row.get('driver_sha256')!=driver_hash:
                raise ValueError('adaptive operator/driver checkpoint differs; preserve it and use a new output directory')
            report['cases'].append(row);print('RESUME',path.name,flush=True);continue
        energy,weight,prop=thresholds[case]
        settings=DressedSelectionSettings(roots=a.roots,maximum_iterations=100,promotion_batch=24,
            energy_score_threshold_cm=energy,wavefunction_weight_threshold=weight,
            property_strength_threshold=prop,maximum_external_amplitude=.15,workers=4)
        t=time.monotonic();print('START',name,case,'dimension',4*n,flush=True)
        result=solve_grouped_selected_vci(hop,states,initial,settings=settings,
            grouping=GroupedSelectionSettings(grouping='symmetry'),selection_properties=(dop,),symmetry=symmetry)
        overlap=exact_u.conj().T@result.approximate_wavefunctions
        ii,jj=linear_sum_assignment(-abs(overlap)**2)
        match=jj[np.argsort(ii)]
        energies=result.energies_cm[match]
        moments=grouped_transition_matrix(dop,result,character=(-1,))[np.ix_(match,match)]
        delta=(energies-energies[0])-(exact_e-exact_e[0])
        relative=abs(moments[0,lines])**2/strength[lines]-1
        union=set(i for space in result.spaces for i in space.result.variational_indices)
        row=dict(name=case,source_hash=report['source_hash'],operator_sha256=operator_hash,
            driver_sha256=driver_hash,roots=a.roots,settings=asdict(settings),
            converged=result.converged,groups=len(result.spaces),selected_union=len(union),
            maximum_selected_per_group=max(len(space.result.variational_indices) for space in result.spaces),
            seconds=time.monotonic()-t,minimum_reference_overlap=float(np.min(abs(overlap[np.arange(a.roots),match])**2)),
            maximum_line_frequency_error_cm=float(np.max(abs(delta[lines]))),
            maximum_relative_strength_error=float(np.max(abs(relative))),
            line_frequency_errors_cm=delta[lines].tolist(),line_relative_errors=relative.tolist(),
            spaces=[dict(character=space.symmetry_character,target_ids=space.target_ids,
                selected=len(space.result.variational_indices),external=len(space.result.wave_operator.external),
                iterations=[asdict(it) for it in space.result.iterations]) for space in result.spaces])
        row['passed']=bool(row['converged'] and row['maximum_line_frequency_error_cm']<1e-4
            and row['maximum_relative_strength_error']<1e-4 and row['minimum_reference_overlap']>.9999)
        path.write_text(json.dumps(row,default=serial,indent=2)+'\n')
        np.savez_compressed(path.with_suffix('.npz'),energies=energies,moments=moments,
            approximate_wavefunctions=result.approximate_wavefunctions[:,match])
        report['cases'].append(row)
        print('CASE',case,'Pmax',row['maximum_selected_per_group'],'union',row['selected_union'],
            'dnu',row['maximum_line_frequency_error_cm'],'dS/S',row['maximum_relative_strength_error'],
            'passed',row['passed'],'seconds',row['seconds'],flush=True)
    report['passed']=report['cases'][-1]['passed']
    (a.output/(name+'_summary.json')).write_text(json.dumps(report,default=serial,indent=2)+'\n')
    print('SUMMARY',name,report['passed'],flush=True)
    if not report['passed']:raise SystemExit('adaptive acceptance tolerances failed')


if __name__=='__main__':main()
