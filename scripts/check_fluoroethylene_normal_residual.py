"""Contract the unchanged source residual in saved PDVCI control roots.

Uses FullMetricWeakForm; this retained-root check does not certify omitted
root/configuration errors or replace the complete intensity protocol.
"""
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_polyspherical_field import NativeFluoroethyleneField
from matrix_trinity.native_pes_hamiltonian import harmonic_oscillator_quadrature
from matrix_trinity.full_metric_weak_form import (ContractedQuadratureBlock,
    ContractedProductRule, FullMetricWeakForm, RovibPointField,
    sample_contracted_product_indices)
from matrix_dvr.analytic_bath import polynomial_basis
from matrix_pdvci import ProductSymmetry, DressedSelectionSettings, solve_dressed_selected_vci
from validate_coupled_adaptive_fluoroethylene import FiniteOperator


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--states',type=Path,required=True)
    p.add_argument('--power',type=int,choices=(18,20,22),required=True)
    p.add_argument('--seed',type=int,choices=(20261121,20261122),required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    identity=dict(control_sha256=hashlib.sha256(a.control.read_bytes()).hexdigest(),
        states_sha256=hashlib.sha256((a.states/'states.pkl').read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),power=a.power,seed=a.seed)
    ip=a.output/'identity.json'
    if ip.exists() and json.loads(ip.read_text())!=identity:raise ValueError('preserve prior residual checkpoint')
    ip.write_text(json.dumps(identity,indent=2)+'\n')
    if (a.output/'report.json').exists():print('RESUMED_COMPLETED_RESIDUAL');return
    start=time.monotonic();data=np.load(a.control)
    result=pickle.loads((a.states/'states.pkl').read_bytes());u=result.approximate_wavefunctions
    rows=np.array(result.states);levels=int(rows.max())+1
    x,f,d=harmonic_oscillator_quadrature(24,levels)
    blocks=tuple(ContractedQuadratureBlock(x[:,None],f,d[:,None,:]) for _ in range(12))
    # Pair the existing joint proposal under the exact molecular reflection.
    ids,prob=sample_contracted_product_indices(blocks,rows[:91],sample_power=a.power-1,
        seed=a.seed,uniform_fraction=.1,maximum_workspace_bytes=4*1024**3)
    parity=np.array([1,-1,-1,1,-1,1,1,1,1,1,1,1])
    reflected=ids.copy();reflected[:,parity==-1]=23-reflected[:,parity==-1]
    ids=np.vstack((ids,reflected));prob=np.r_[prob,prob]
    field=NativeFluoroethyleneField(a.campaign,'curvilinear_fit_derivative_only_tracecal4')
    coordinate_id=field.normal_flat_field(np.zeros((1,12))).coordinate_id
    iu=(data['metric_upper_i'],data['metric_upper_j'])
    def control(q):
        value=polynomial_basis(q,data['powers'],np.ones(12))@data['coefficients']
        g=np.zeros((len(q),15,15));g[:,iu[0],iu[1]]=value[:,:-1];g[:,iu[1],iu[0]]=value[:,:-1]
        return RovibPointField(g,np.zeros_like(q),field.source.potential(q)+value[:,-1],
            field.source.dipole(q),coordinate_id,'saved exact polynomial quadrature control')
    rule=ContractedProductRule(blocks,rows,field.normal_flat_field,coordinate_id=coordinate_id,
        indices=ids,probabilities=prob,batch_size=128,maximum_points=2**22,
        maximum_workspace_bytes=32*1024**3)
    print('CACHE_SOURCE_AND_CONTROL',len(ids),'basis',len(rows),'roots',u.shape[1],flush=True)
    h=np.load(a.states/'hamiltonian.npy')
    owner=FullMetricWeakForm(rule,reference_hamiltonian=h,reference_field=control)
    print('PROJECT_SOURCE_RESIDUAL','seconds',time.monotonic()-start,flush=True)
    projected=owner.project(transform=u,include_properties=False)
    hp=projected['hamiltonian_cm']
    labels=tuple(result.root_symmetries)
    symmetry=ProductSymmetry((labels,))
    states=tuple((i,) for i in range(len(labels)))
    op=FiniteOperator(hp,states,(object(),))
    corrected=solve_dressed_selected_vci(op,states,states,
        settings=DressedSelectionSettings(roots=len(states),workers=4),symmetry=symmetry)
    transform=corrected.approximate_wavefunctions
    moments=np.array([transform.conj().T@(u.conj().T@np.load(a.states/f'dipole_{axis}.npy')@u)@transform
                      for axis in range(3)])
    energies=corrected.energies_cm;origins=energies-energies[0]
    strength=np.sum(abs(moments[:,0])**2,axis=0)
    report=dict(host=host,identity=identity,origins_cm=origins.tolist(),
        vibrational_strengths_D2=strength.tolist(),
        source_residual_projected_max_cm=float(np.max(abs(hp-np.diag(result.energies_cm)))),
        retained_control_roots=len(states),source_residual_included=True,
        omitted_configuration_error_certified=False,molecular_intensity_accepted=False,
        seconds=time.monotonic()-start)
    np.savez(a.output/'residual_projection.npz',hamiltonian=hp,transform=transform,moments=moments)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('SOURCE_PROJECTED_ORIGINS',origins.tolist(),flush=True)
    print('SOURCE_PROJECTED_STRENGTHS',strength.tolist(),flush=True)

if __name__=='__main__':main()
