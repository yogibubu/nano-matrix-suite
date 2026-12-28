"""Prepare, but NEVER launch, a finite 36-Force dipole validation plan."""
from pathlib import Path
import argparse
import hashlib
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_field import ResidentFluoroethyleneField,BOHR
from fluoroethylene_reference import METHOD,ATOMS,BASIS_SHA256,write_frozen
from matrix_dvr.analytic_fit_policy import validate_sample_plan


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve()
    basis_path=root/'3F12red.gbs';basis=basis_path.read_text()
    if hashlib.sha256(basis_path.read_bytes()).hexdigest()!=BASIS_SHA256:raise ValueError('basis changed')
    checkpoint=root/'vinyl_freq.chk'
    if not checkpoint.exists():raise ValueError('completed reference checkpoint required')
    validate_sample_plan(sample_count=117,sample_budget=117,adaptive_qm=False)
    h=np.ones((12,12),int)
    for i in range(11):
        for j in range(11):
            d=(i-j)%11;character=0 if d==0 else 1 if pow(d,5,11)==1 else -1
            h[i+1,j+1]=character-int(i==j)
    if not np.array_equal(h@h.T,12*np.eye(12,dtype=int)):raise AssertionError('Paley sign design failed')
    c=ResidentFluoroethyleneField(root,'curvilinear_fit_derivative_only','curvilinear')
    r=ResidentFluoroethyleneField(root,'rectilinear_fit_derivative_only','rectilinear')
    directory=root/'proposed_dipole_validation36_inputs';directory.mkdir(exist_ok=True)
    points=[];predictions=[]
    for row in range(12):
        for level,tag in ((-np.sqrt(3),'minus'),(0.,'zero'),(np.sqrt(3),'plus')):
            q=np.r_[level,h[row,1:]/np.sqrt(2)]
            s,_=c.geometry.valence(q[None]);x,_=c.geometry.embedded(s);x=x[0]
            qr=(x-c.geometry.origin).reshape(18)@c.geometry.left.T
            name=f'dipval36_h{row:02d}_{tag}'
            geometry='\n'.join(atom+' '+' '.join(f'{v:.12f}' for v in xyz) for atom,xyz in zip(ATOMS,x*BOHR))
            text=(f'%oldchk={checkpoint}\n%chk={root/(name+".chk")}\n%nprocshared=8\n%mem=16GB\n'
                +METHOD+' Force Density=Current Guess=Read\n\nProposed fixed DMS validation point; not launched\n\n0 1\n'
                +geometry+'\n\n'+basis+'\n')
            path=directory/(name+'.gjf')
            if path.exists() and path.read_text()!=text:raise ValueError('frozen proposed input changed')
            path.write_text(text)
            pc=c.dipole(q[None])[0];pr=r.dipole(qr[None])[0]
            predictions.append((pc,pr));points.append(dict(name=name,sign_row=row,target_level=tag,q_curvilinear=q.tolist(),
                xyz_angstrom=(x*BOHR).tolist(),input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                predicted_curvilinear_dipole_D=pc.tolist(),predicted_rectilinear_dipole_D=pr.tolist()))
    values=np.array(predictions).reshape(12,3,2,3)
    contrasts=np.mean((values[:,0]+values[:,2]-2*values[:,1])/3,axis=0)
    plan=dict(schema='matrix.fluoroethylene.targeted_dipole_validation.v1',approved=False,
        preparation_host=host,maximum_new_force_jobs=36,maximum_new_frequency_jobs=0,
        source_electronic_geometries_reused=81,total_frozen_geometry_budget=117,
        method=METHOD,route='Force Density=Current Guess=Read',basis_sha256=BASIS_SHA256,
        maximum_simultaneous_jobs=4,threads_per_job=8,memory_gb_per_job=16,compute_host='MAC-STUDIO',
        automatic_QM_enrichment=False,electronic_jobs_launched=0,
        design=dict(target_normal_mode=0,spectroscopic_label='nu9; 2nu9 overtone',target_levels=[-float(np.sqrt(3)),0.,float(np.sqrt(3))],
            spectator_amplitude=float(1/np.sqrt(2)),orthogonal_sign_rows=h.tolist(),
            purpose='independent wavefunction-region validation of both dipole models and the retained PES; no unapproved fit enrichment'),
        contrast_definition='mean_s[mu(-sqrt(3),s)+mu(+sqrt(3),s)-2mu(0,s)]/3; spectator signs have zero means and unit covariance before scaling',
        quartic_interpretation='through degree four this contrast equals D2_00 + (D4_0000 + sum_j!=0 D4_00jj)/4; it is a validation diagnostic, not an exact anharmonic transition moment',
        predicted_contrasts_D=contrasts.tolist(),points=points,
        approval_gate='No job may run before explicit user approval of this exact plan SHA256. A deficient fit does not authorize further electronic points.')
    path=root/'proposed_dipole_validation36.json';write_frozen(path,plan)
    (root/'proposed_dipole_validation36.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest()+'\n')
    print('PREPARED ONLY',len(points),'new Force inputs; zero jobs launched; contrasts',contrasts.tolist(),flush=True)


if __name__=='__main__':main()
