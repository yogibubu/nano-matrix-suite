"""Resolve DMS model differences directly on two coupled transition densities.

The fixed nuclear Hamiltonian is diagonalized once. No new Hamiltonian or
electronic points are evaluated. Integrating the selected amplitudes avoids
constructing every dipole matrix element in the 512-state reference space.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from full_metric_benchmark_common import require_compute_host
from analyze_fluoroethylene_ir import body_fixed_direction_cosines,angular_momentum_operators
from fluoroethylene_field import ResidentFluoroethyleneField
from matrix_trinity import ContractedQuadratureBlock
from rovib_block_sampling import sample_block_marginals
from rovib_kinetic_polynomial_control import CoefficientPolynomial
from rovib_projected_property_control import project_polynomial


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('campaign','raw','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--power',type=int,default=22);p.add_argument('--seed',type=int,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve();a.output.mkdir(exist_ok=True,parents=True)
    driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();source_hash=hashlib.sha256(a.raw.read_bytes()).hexdigest()
    name=f'CH2CHF_overtone_density_p{a.power}_s{a.seed}';out=a.output/(name+'.json');checkpoint=a.output/(name+'_checkpoint.npz')
    if out.exists():raise ValueError('preserve completed transition-density integration')
    saved=np.load(a.raw);meta=json.loads(a.raw.with_suffix('.json').read_text());source=meta['source_candidate_metadata']
    if source['chart']!='curvilinear' or meta.get('dipole_field_label'):raise ValueError('native calibrated C baseline required')
    calibration=json.loads((root/meta['dipole_calibration_file']).read_text())
    if calibration.get('correction_shape')!='bath':raise ValueError('bath-calibrated C baseline required')
    validation=json.loads((root/'dipole_validation36_report.json').read_text())
    labels=(source['field_label'],'rectilinear_fit_derivative_only')
    alternative_hash=hashlib.sha256((root/f'field_{labels[1]}.npz').read_bytes()).hexdigest()
    if alternative_hash!=validation['models'][labels[1]]['field_sha256']:raise ValueError('validated alternative DMS changed')
    c=ResidentFluoroethyleneField(root,labels[0],'curvilinear');r=ResidentFluoroethyleneField(root,labels[1],'rectilinear')
    physical=hashlib.sha256((root/f'field_{labels[0]}.npz').read_bytes()+(root/meta['dipole_calibration_file']).read_bytes()+(root/'reference.json').read_bytes()).hexdigest()
    if physical!=str(saved['field_sha256']):raise ValueError('baseline field identity mismatch')
    e,u=eigh(saved['hamiltonian_cm']);n=len(e);number=8
    phi=body_fixed_direction_cosines(0,1)[:,0,:];rotor=phi.conj().T;rotor/=np.linalg.norm(rotor,axis=0)[None,:]
    angular=np.array([rotor.conj().T@j@rotor for j in angular_momentum_operators(1)])
    h=np.kron(saved['hamiltonian_cm'],np.eye(3)).astype(complex)
    h+=np.einsum('aij,akl->ikjl',saved['coriolis_cm'],angular).reshape(3*n,3*n)
    h+=np.einsum('abij,akm,bml->ikjl',saved['rotational_cm'],angular,angular).reshape(3*n,3*n)
    eu,w=eigh(np.real_if_close(h),subset_by_index=(0,3*number+23));model=np.zeros((3*n,number*3),complex)
    for v in range(number):
        rv=np.einsum('i,abij,j->ab',u[:,v].conj(),saved['rotational_cm'],u[:,v])
        _,rotation=eigh(np.einsum('ab,akm,bml->kl',rv,angular,angular))
        model[:,3*v:3*v+3]=np.einsum('i,kl->ikl',u[:,v],rotation).reshape(3*n,3)
    ii,jj=linear_sum_assignment(-abs(model.conj().T@w)**2);ordering=jj[np.argsort(ii)]
    w=w[:,ordering];eu=eu[ordering];phase=np.diag(model.conj().T@w);w=w*np.exp(-1j*np.angle(phase))[None,:]
    columns=[u[:,0]];indices=[18,19];dc=phi@rotor
    for states in (w,model):
        for index in indices:
            folded=states[:,index].reshape(n,3)@dc.T
            columns.extend(folded[:,axis] for axis in range(3))
    reference_columns=np.column_stack(columns);transform=saved['precontraction_coefficients']@reference_columns
    baseline=np.zeros((2,2),complex)
    for kind in range(2):
        for line in range(2):
            for axis in range(3):
                col=1+kind*6+line*3+axis
                baseline[kind,line]+=u[:,0].conj()@saved['dipole_debye'][axis]@reference_columns[:,col]
    blocks=[]
    for b,detail in enumerate(source['block_details']):
        key=hashlib.sha256(json.dumps(detail['identity'],sort_keys=True).encode()).hexdigest()
        with np.load(root/'correlated_block_cache'/'curvilinear'/f'block_{b}_{key[:12]}.npz') as data:
            blocks.append(ContractedQuadratureBlock(data['coordinates'],data['values'],data['derivatives']))
    order=np.array(source['mode_order']);target=int(np.flatnonzero(order==0)[0]);terms={}
    for j in range(12):
        if j!=target:
            powers=np.zeros(12,int);powers[target]=2;powers[j]=2;terms[tuple(powers)]=np.array(1.)
    exact=project_polynomial(CoefficientPolynomial(terms),blocks,saved['product_configurations'],transform)
    measured=np.array(validation['observed_contrast']['mean_D'])
    rc=(measured-np.array(validation['models'][labels[1]]['predicted_contrast']['mean_D']))/11.;rc[2]=0.
    difference=rc-np.array(calibration['correction_coefficients_D']);exact_delta=np.zeros((2,2),complex)
    for kind in range(2):
        for line in range(2):
            for axis in range(3):exact_delta[kind,line]+=difference[axis]*exact[0,1+kind*6+line*3+axis]
    rows=saved['product_configurations'];pre=saved['precontraction_coefficients']
    ids,prob=sample_block_marginals(blocks,rows,np.sum(abs(pre[:,:32])**2,axis=1),a.power,a.seed,antithetic=True)
    delta=np.zeros((2,2),complex);begin=0
    if checkpoint.exists():
        previous=np.load(checkpoint)
        if str(previous['driver_sha256'])!=driver or str(previous['raw_sha256'])!=source_hash or str(previous['alternative_sha256'])!=alternative_hash:raise ValueError('resume identity mismatch')
        delta=previous['delta'];begin=int(previous['next_sample']);print('RESUME TRANSITION DENSITY',begin,flush=True)
    batch=2048
    for start in range(begin,len(ids),batch):
        stop=min(start+batch,len(ids));index=ids[start:stop];product=np.ones((len(index),len(rows)))
        for b,block in enumerate(blocks):product*=block.values[index[:,b,None],rows[None,:,b]]
        values=(product@transform)/np.sqrt(len(ids)*prob[start:stop,None])
        q=np.concatenate([block.coordinates[index[:,b]] for b,block in enumerate(blocks)],axis=1)
        original=np.empty_like(q);original[:,order]=q
        s,_=c.geometry.valence(original);x,_=c.geometry.embedded(s);qr=(x-c.geometry.origin).reshape(len(x),18)@c.geometry.left.T
        dd=r.dipole(qr)-c.dipole(original)
        for kind in range(2):
            for line in range(2):
                ket=values[:,1+kind*6+line*3:4+kind*6+line*3]
                delta[kind,line]+=np.sum(values[:,0].conj()*np.sum(dd*ket,axis=1))
        if stop%(128*batch)==0 or stop==len(ids):
            np.savez(checkpoint,delta=delta,next_sample=stop,driver_sha256=driver,raw_sha256=source_hash,alternative_sha256=alternative_hash)
            print('DENSITY SAMPLES',stop,'/',len(ids),flush=True)
    updated=baseline+delta+exact_delta;lines=[]
    for line,index in enumerate(indices):
        lines.append(dict(upper_vibration=6,upper_level=line,frequency_cm=float(eu[index]-e[0]),
            C_strength_D2=float(abs(baseline[0,line])**2),R_strength_D2=float(abs(updated[0,line])**2),
            R_over_C=float(abs(updated[0,line]/baseline[0,line])**2),
            C_HW_factor=float(abs(baseline[0,line]/baseline[1,line])**2),R_HW_factor=float(abs(updated[0,line]/updated[1,line])**2)))
    report=dict(host=host,driver_sha256=driver,raw_sha256=source_hash,samples=len(ids),power=a.power,seed=a.seed,
        alternative_sha256=alternative_hash,
        baseline_amplitudes_real=baseline.real.tolist(),baseline_amplitudes_imag=baseline.imag.tolist(),
        difference_amplitudes_real=(delta+exact_delta).real.tolist(),difference_amplitudes_imag=(delta+exact_delta).imag.tolist(),
        lines=lines,scope=__doc__,calibration_limitations=calibration['scope'])
    out.write_text(json.dumps(report,indent=2)+'\n');print('TRANSITION DENSITY COMPLETE',lines,flush=True)


if __name__=='__main__':main()
