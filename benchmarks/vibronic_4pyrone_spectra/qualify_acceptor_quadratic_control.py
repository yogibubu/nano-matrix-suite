"""Independent exactly integrated variance control for the full native PES.

The native potential is unchanged: production integrates the complete native
residual minus a frozen pilot polynomial, adding that polynomial back exactly.
"""
import argparse
import hashlib
import json
import os
import socket
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_pdvci.block_quadrature import BlockProductQuadrature
from matrix_pdvci.residual_control import QuadraticResidualControl, fit_residual_polynomial_control
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR


def run(root,powers):
    started = perf_counter(); base = root/'selected-coupled-acceptors/k1187-q64'
    output = base.with_name(base.name+'-quadratic'); output.mkdir(exist_ok=True)
    with np.load(base/'prepared.npz') as p: data = {k:p[k] for k in p.files}
    if not (output/'prepared.npz').exists(): os.link(base/'prepared.npz',output/'prepared.npz')
    tables = [data[f'functions_{i}'] for i in range(25)]
    model = BlockProductQuadrature(tables,data['rows'])
    axes = [data['bath_axis'][:,None]]*24+[
        np.stack(np.meshgrid(*([data['core_axis']]*3),indexing='ij'),axis=-1).reshape(-1,3)]
    def coordinates(ids):
        return np.column_stack([axes[i][ids[:,i]] for i in range(25)])
    ref = json.loads((root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/result.json').read_text())
    z = np.load(root/'common-native-cuts.npz'); core = np.array(ref['modes_1based'])-1
    order = np.r_[np.setdiff1d(np.arange(27),core),core]
    meta = json.loads((root/'preparation.json').read_text())
    pilot_path = output/'pilot.npz'
    if pilot_path.exists():
        with np.load(pilot_path) as p:
            if str(p['identity']) != str(data['identity']): raise ValueError('pilot preparation changed')
            control = QuadraticResidualControl(**{k:p[k] for k in ('center','scale','constant','linear','quadratic')})
    else:
        field = Path('/local/scratch/home/enzo/matrix_jobs/sati_native_zaff4_repair_20261023/zaff4-final-refinement1/paper-models/S0/native-field.json')
        if hashlib.sha256(field.read_bytes()).hexdigest() != meta['field_hashes']['S0']: raise ValueError('frozen field changed')
        plan = CompiledNativeEnergyPlan(load_native_pic_field(field))
        ids = model.sample(qmc.Sobol(model.uniform_dimensions,scramble=True,seed=20261123).random_base2(12))
        q = coordinates(ids); physical = np.empty_like(q); physical[:,order] = q
        midpoint = sum(-np.linalg.solve(z[s+'_kq_cm'],z[s+'_linear_cm']) for s in ('S0','T1'))/2
        xyz = z['reference_angstrom']+np.einsum('m,mac->ac',midpoint,z['displacement_angstrom'])
        full = xyz+np.einsum('pm,mac->pac',physical,z['displacement_angstrom'])
        core_xyz = xyz+np.einsum('pm,mac->pac',physical[:,core],z['displacement_angstrom'][core])
        values = (plan.energies(full,workers=8)-plan.energies(core_xyz,workers=8))*CM_PER_HARTREE
        values -= data['bath_potential'][np.arange(24)[None,:],ids[:,:24]].sum(axis=1)
        control = fit_residual_polynomial_control(q,values,degree=2,maximum_workspace_bytes=512*1024**2)
        np.savez_compressed(pilot_path,**vars(control),identity=data['identity'],indices=ids,values=values)
    with np.load(base/'p16-s20261112-residual.npz') as p:
        original_rms = float(np.sqrt(np.mean(p['residual']**2)))
        remaining_rms = float(np.sqrt(np.mean((p['residual']-control.values(coordinates(p['indices'])))**2)))
    validation = dict(host=socket.getfqdn(),pilot_seed=20261123,pilot_samples=4096,
        independent_validation_samples=65536,original_residual_RMS_cm=original_rms,
        controlled_residual_RMS_cm=remaining_rms,ratio=remaining_rms/original_rms,
        potential_modified=False,full_molecular_rate_converged=False)
    (output/'control-validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(validation),flush=True)
    if remaining_rms >= .9*original_rms:
        return
    exact_path = output/'exact-control.npz'
    if exact_path.exists():
        with np.load(exact_path) as p:
            if str(p['identity']) != str(data['identity']): raise ValueError('control projection changed')
            exact = p['matrix']
    else:
        exact = control.project_blocks(tables,axes,data['rows'],maximum_workspace_bytes=4*1024**3)
        np.savez_compressed(exact_path,matrix=exact,identity=data['identity'])
    factor = GOLDEN_RULE_FACTOR*(ref['SOC_cm']/CM_PER_HARTREE)**2; sigma = ref['gaussian_sigma_cm']
    target = data['initial_energy']-ref['gap_final_minus_initial_cm']
    for power in powers:
        for seed in (20261112,20261113):
            destination = output/f'p{power}-s{seed}.json'
            if destination.exists(): continue
            sample = base/f'p{power}-s{seed}-residual.npz'
            if not sample.exists(): continue
            with np.load(sample) as p: ids,residual = p['indices'],p['residual']
            remaining = residual-control.values(coordinates(ids))
            correction,gram = model.project(ids,remaining,workers=16)
            matrix = np.diag(data['diagonal'])+data['mixed']+exact+correction
            energies,vectors = eigh(matrix,check_finite=False)
            amplitude = vectors.T@data['doorway']
            rate = factor*np.sum(abs(amplitude)**2*np.exp(-.5*((energies-target)/sigma)**2))/(sigma*np.sqrt(2*np.pi))
            report = dict(host=socket.getfqdn(),products=len(data['rows']),sample_power=power,seed=seed,
                coupled_finite_basis_rate_s_1=float(rate),independent_quadratic_control=True,
                control_validation=validation,gram_diagonal_range=[float(gram.min()),float(gram.max())],
                frozen_field_hashes=meta['field_hashes'],potential_modified=False,
                maximum_eigen_residual_cm=float(np.linalg.norm(matrix@vectors-vectors*energies,axis=0).max()),
                source_couplings_included=False,full_molecular_rate_converged=False,seconds_since_start=perf_counter()-started)
            np.savez_compressed(destination.with_suffix('.npz'),energies=energies,vectors=vectors,
                doorway=data['doorway'],original_configurations=data['original_configurations'])
            destination.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--powers',nargs='+',type=int,default=[16,18,19,20]); args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified Oracle compute host required')
    if any(not 12<=p<=20 for p in args.powers): raise ValueError('bounded saved quadrature powers required')
    with threadpool_limits(16): run(args.root,args.powers)
