"""Complete outstanding hybrid-rate controls on Oracle from archived inputs.

Completed Mac Studio rates and the original Wagner comparator remain intact.
Only new convergence controls are evaluated. No PES/SCF call or new WL walk.
"""
import hashlib,json,socket
from pathlib import Path
import numpy as np
import recalculate_ethane_adiabatic_lam_sam as coupled
from freeze_reference_sctst_sct import compute_spectra,complete_statistics
from recalculate_ethane_diagonal_lam_rates import thermal
from matrix_kinetics.rates import HC_OVER_KB_CM_K


def portable_frozen_measure(model,states,shell,folder,*,reference_path=None,validation_path=None):
    """Reuse original WL weights only after complete quadratic-model checks.

    Different BLAS/libm platforms need not produce byte-identical floating
    coefficients. A complete two-quanta shell determines every coefficient
    of the occupation polynomial. A complete one-quanta shell checks all
    admitted energies; quadratic occupation terms vanish in that domain.
    Original weights and their provenance stay
    untouched; no hash is replaced or convergence requirement relaxed.
    """
    packet=np.load(folder/'frozen_WL_measure.npz')
    meta=json.loads((folder/'frozen_WL_measure.json').read_text())
    reference_path=folder/'author_wagner/wagner_request.npz' if reference_path is None else Path(reference_path)
    reference=np.load(reference_path)['A']
    if (shell<1 or not np.array_equal(packet['states'],states)
            or not meta['converged'] or not meta['measurement_complete']
            or model.y_tensor_cm is not None or reference.shape!=(len(states),)
            or not np.all(np.isfinite(reference))):
        raise ValueError('portable check requires the identical complete quadratic shell and qualified WL measure')
    lookup={tuple(s):i for i,s in enumerate(states)};n=states.shape[1];zero=np.zeros(n,int)
    a0=float(reference[lookup[tuple(zero)]]);single=np.empty(n);x=np.zeros((n,n))
    for i in range(n):
        ei=zero.copy();ei[i]=1;single[i]=reference[lookup[tuple(ei)]]-a0
    if shell>=2:
        for i in range(n):
            ei=zero.copy();ei[i]=2;x[i,i]=(reference[lookup[tuple(ei)]]-a0-2*single[i])/2
            for j in range(i):
                ei=zero.copy();ei[i]=ei[j]=1
                x[i,j]=x[j,i]=reference[lookup[tuple(ei)]]-a0-single[i]-single[j]
    elif len(states)!=n+1 or np.any(states.sum(axis=1)>1):
        raise ValueError('complete one-quanta domain required when quadratic terms are inactive')
    errors=dict(zero_point_cm=abs(model.zero_point_cm-a0),
        fundamentals_cm=float(max(abs(model.fundamentals_cm-single))),
        complete_shell_energies_cm=float(max(abs(model.energies(states)-reference))))
    if shell>=2:errors['x_matrix_cm']=float(np.max(abs(model.x_matrix_cm-x)))
    if max(errors.values())>1e-7:
        raise ValueError('occupation model changed beyond cross-platform roundoff: '+str(errors))
    destination=coupled.OUT/'portable_WL_identity.json' if validation_path is None else Path(validation_path)
    coupled.frozen.save(destination,dict(compute_host=socket.gethostname(),
        original_WL_fingerprint=meta['fingerprint'],coefficient_errors=errors,tolerance_cm=1e-7,
        original_weights_reused=True,new_WL_walks=0,
        quadratic_coefficients_identified=shell>=2,
        reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        validation_scope='complete admitted occupation domain; quadratic terms inactive for shell one' if shell==1 else 'complete quadratic polynomial and admitted domain'))
    return packet['weights'],meta


def control(*,basis_size=121,subdivisions=4,angular_grid_size=4096):
    if socket.gethostname()!='oracle.sns.it':raise RuntimeError('verified oracle.sns.it required')
    d,domain,source,arcs,levels,diagnostics,folder=coupled.build(basis_size=basis_size,
        angular_grid_size=angular_grid_size)
    reference=json.loads((coupled.OUT/'selected_SAM/diagonal_b121_de10_s4/rates.json').read_text())
    required=int(reference['completed_LAM_channels']);center=int(np.argmin(abs(arcs)))
    lam0=float(levels[center,0]);d=dict(d,extra_spectral_sectors=[])
    E=d['energies'];dummy=np.broadcast_to(np.zeros((len(d['states']),1,1)),(len(d['states']),len(levels[center]),len(E)))
    floor=np.maximum(np.maximum(d['values'][0,:,None]+levels[0,None,:]-lam0,
        d['values'][-1,:,None]+levels[-1,None,:]-lam0),d['R0'])
    beta=HC_OVER_KB_CM_K/d['T']
    upper=np.exp(-beta[None,None,:]*(floor[:,:,None]-d['origin']))/beta
    bounds=complete_statistics(d,E,dummy,save_spectra=False,thermal_integrals=upper)['rates']/3.
    label=f'hybrid_b{basis_size}_de10_s{subdivisions}_g{angular_grid_size}'
    directory=coupled.OUT/'oracle_controls'/label;directory.mkdir(parents=True,exist_ok=True)
    numerical=hashlib.sha256(b''.join(np.asarray(x).tobytes() for x in
        (d['A'],d['B'],d['C'],d['values'],levels,E,d['path'].effective_mass_ratio,
         d['weights'],d['logden'],d['model'].fundamentals_cm,d['model'].x_matrix_cm))
        +Path(__file__).read_bytes()).hexdigest()
    total=np.zeros((len(d['states']),1,len(beta)))
    for j in range(levels.shape[1]):
        cache=directory/f'channel_{j:03d}.npz'
        if cache.exists():
            saved=np.load(cache)
            if str(saved['fingerprint'])!=numerical:raise ValueError('different oracle control checkpoint')
            contribution=saved['thermal']
        else:
            values=d['values']+levels[:,j,None]-lam0
            current=dict(d,case=f'Oracle_adiabatic_LAM_{j}',values=values,
                A=d['A']+levels[center,j]-lam0,
                path=coupled.replace(d['path'],adiabatic_potential_cm=values[:,0]))
            e,p,_=compute_spectra(current,only_hybrid=True,subdivisions=subdivisions)
            contribution=thermal(p,e,current)
            np.savez_compressed(cache,thermal=contribution,fingerprint=numerical)
        total+=contribution/3.
        result=complete_statistics(d,E,dummy[:,:1],save_spectra=False,thermal_integrals=total)
        remainder=bounds[j+1:].sum(axis=0);relative=remainder/result['rates'][0]
        coupled.frozen.save(directory/'progress.json',dict(completed_LAM_channels=j+1,
            remaining_finite_DVR_relative_upper_bound=relative,rates=result['rates'][0]))
        print(label,'CHANNEL',j,'bound',max(relative),flush=True)
        if j+1>=required and max(relative)<.001:break
    result.update(compute_host=socket.gethostname(),temperatures_K=d['T'],
        hybrid_rates=result['rates'][0],relative_change_from_Mac_Studio=result['rates'][0]/np.array(reference['rates'][3])-1,
        basis_size=basis_size,subdivisions=subdivisions,angular_grid_size=angular_grid_size,
        completed_LAM_channels=j+1,remaining_finite_DVR_relative_upper_bound=relative,
        new_PES_calls=0,new_electronic_calculations=0,new_WL_walks=0,
        existing_production_rates_reused=True,input_fingerprint=numerical)
    coupled.frozen.save(directory/'rates.json',result)
    return result


def run():
    coupled.frozen.frozen_measure=portable_frozen_measure
    results={}
    for label,parameters in [('basis101',dict(basis_size=101)),
            ('spatial6',dict(subdivisions=6)),('angular6144',dict(angular_grid_size=6144))]:
        result=control(**parameters)
        results[label]=dict(relative_changes=result['relative_change_from_Mac_Studio'],
            maximum_relative_change=float(max(abs(result['relative_change_from_Mac_Studio']))),
            completed_LAM_channels=result['completed_LAM_channels'])
        coupled.frozen.save(coupled.OUT/'oracle_numerical_controls.json',dict(
            compute_host=socket.gethostname(),controls=results,complete=len(results)==3,
            numerical_one_percent_gate=all(r['maximum_relative_change']<.01 for r in results.values()),
            production_rates_recomputed=False,new_PES_calls=0,new_WL_walks=0))
    print('ORACLE_CONTROLS_COMPLETE',results,flush=True)


if __name__=='__main__':run()
