"""Finite-temperature emission with torsion-dependent Gaussian bath overlaps.

Both surfaces use their existing selected adiabatic eigenstates. A converged
interpolation of bath transition amplitudes is contracted against signed
active operator cross traces. No bath modes are added twice to the trace.
"""
from pathlib import Path
import argparse,json,socket,time
import numpy as np
from scipy.interpolate import BarycentricInterpolator
from numba import set_num_threads
from matrix_dvr.sine_galerkin import sine_product_quadrature
from matrix_trinity.periodic_bath_response import periodic_force_design
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_observables import prepare_operator_bank
from matrix_trinity.displaced_gaussian_bath import DisplacedGaussianBath
from matrix_trinity.coordinate_operator_trace import symmetric_operator_cross_traces
from matrix_trinity.vibronic_product_trace import broadened_trace


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--orders',type=int,nargs='+',default=[3,5,7])
    p.add_argument('--population-tolerance',type=float,default=1e-7)
    p.add_argument('--energy-bin',type=float,default=1.)
    p.add_argument('--basis-count',type=int,default=51)
    p.add_argument('--active-directory',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    set_num_threads(32)
    out=a.output or a.root/'torsion-displaced-overlaps-44';out.mkdir(parents=True,exist_ok=True)
    active=a.active_directory or a.root/'torsion-bath-response-44'
    bank=np.load(a.root/'torsion-refinements-44/bath-bank.npz');field=np.load(a.root/'torsion-refinements-44/native-fields.npz')
    force=np.load(a.root/'torsion-bath-response-44/force-models.npz')
    z=[np.load(active/f'S{s}-modesfraction990-basis{a.basis_count}.npz') for s in (0,1)]
    bath=np.load(a.root/'torsion-path-emission-44/bath-model.npz')
    original=HarmonicVibronicModel(bath['wi'],bath['wf'],bath['J'],bath['shift'],float(bath['gap']),bath['mu'],bath['gradient'])
    model,direction,c,h,_=prepare_operator_bank(original,original.transition_dipole_au-field['mu'],original.transition_gradient_dimensionless_au,np.eye(3)[None,:,:],'emission')
    for s,w in ((1,model.initial_frequencies_cm),(0,model.final_frequencies_cm)):
        if not np.allclose(w,force[f'frequencies{s}'],rtol=1e-10):raise ValueError('Bath mode ordering mismatch')
    e1=z[1]['energies_cm'];e0=z[0]['energies_cm'];pop=np.exp(-(e1-e1[0])/(.6950348004861274*298.15));pop/=pop.sum()
    keep=int(np.searchsorted(np.cumsum(pop),1-a.population_tolerance)+1)
    v1=z[1]['sine_coefficients'][:,:keep];v0=z[0]['sine_coefficients'];count=a.basis_count
    times=bank['times'];bounds=z[1]['bounds'];axes=[sine_product_quadrature([wall],[count],[2*count+1]) for wall in bounds]
    offset=np.deg2rad([8.673265-37.07872,-8.670543+37.07931])
    report=dict(host=socket.getfqdn(),new_electronic_jobs=0,temperature_K=298.15,
                model='Translated Gaussian fibers with full Duschinsky and linear FC/HT; selected adiabatic active Hamiltonians',
                discarded_initial_population=float(pop[keep:].sum()),retained_initial_states=keep,cases=[])
    waves=np.einsum('ai,bj,ijk->abk',axes[0]['values'],axes[1]['values'],v1.reshape(count,count,keep),optimize=True).reshape(-1,keep)
    density=(waves*waves)@pop[:keep];del waves
    qgrid=np.stack(np.meshgrid(*[x['points'][:,0] for x in axes],indexing='ij'),axis=-1).reshape(-1,2)
    di=-(periodic_force_design(qgrid)[0]@force['coefficients1'])/force['frequencies1']
    di[:,np.setdiff1d(np.arange(88),z[1]['selected_modes'])]=0
    local=field['mu'][None,:]+qgrid@field['torsion_dipole_gradient'].T+c[None,:]+di@h.T
    variance=.5*np.sum(abs(h)**2/np.tanh(model.initial_frequencies_cm[None,:]/(2*.6950348004861274*298.15)))
    exact_strength=float(density@(np.sum(abs(local)**2,axis=1)+variance))
    report['local_zero_time_sum_rule']=exact_strength
    for order in a.orders:
        tag=f'order{order}-pop{a.population_tolerance:g}-bin{a.energy_bin:g}'+(f'-basis{count}' if count!=51 else '')
        target=out/(tag+'.npz')
        if target.exists():
            report['cases'].append(json.loads((out/(tag+'.json')).read_text())['case']);continue
        started=time.monotonic()
        nodes=[np.sort((wall[0]+wall[1])/2+(wall[1]-wall[0])/2*np.cos(np.pi*np.arange(order)/(order-1))) for wall in bounds]
        points=np.stack(np.meshgrid(*nodes,indexing='ij'),axis=-1).reshape(-1,2)
        matrices=[]
        for axis,grid in zip(axes,nodes):
            cardinal=BarycentricInterpolator(grid,np.eye(order))(axis['points'][:,0])
            matrices.append(np.array([axis['values'].T@(cardinal[:,j,None]*axis['values']) for j in range(order)]))
        amplitude=np.empty((order**2,len(e0),keep))
        for i in range(order):
            left=np.einsum('ai,ijk->ajk',matrices[0][i],v1.reshape(count,count,keep),optimize=True)
            for j in range(order):
                action=np.einsum('bj,ajk->abk',matrices[1][j],left,optimize=True).reshape(count*count,keep)
                amplitude[i*order+j]=v0.T@action
        partition_error=float(np.max(abs(amplitude.sum(axis=0)-v0.T@v1)))
        print('Projection complete',tag,'states',keep,'partition of unity error',partition_error,flush=True)
        pair_path=out/(tag+'-active.npz')
        if pair_path.exists():
            cache=np.load(pair_path);pairs=cache['pairs'];traces=cache['traces']
        else:
            pairs,traces=symmetric_operator_cross_traces(amplitude,e1[:keep],e0,pop[:keep],times,energy_bin_cm=a.energy_bin)
            np.savez(pair_path,pairs=pairs,traces=traces)
        del amplitude
        displacements=[]
        for s,q in ((1,points),(0,points+offset)):
            displacement=-(periodic_force_design(q)[0]@force[f'coefficients{s}'])/force[f'frequencies{s}']
            # Use exactly the same independently selected mode sets as Ha.
            excluded=np.setdiff1d(np.arange(88),z[s]['selected_modes']);displacement[:,excluded]=0
            displacements.append(displacement)
        constants=field['mu'][None,:]+points@field['torsion_dipole_gradient'].T+c[None,:]
        kernel=DisplacedGaussianBath(model,*displacements,constants,h,298.15,direction=direction)
        correlation=np.empty(len(times),complex);max_asymmetry=0.
        weights=np.where(pairs[:,0]==pairs[:,1],1.,2.)
        for it,t in enumerate(times):
            K=kernel.evaluate(t,bank['correlations'][0,it])
            max_asymmetry=max(max_asymmetry,float(np.max(abs(K-K.T))))
            correlation[it]=np.dot(weights*K[pairs[:,0],pairs[:,1]],traces[:,it])
        if max_asymmetry>1e-7:raise RuntimeError('Real operator cross kernel lost transpose symmetry')
        x,y=broadened_trace(correlation,times,float(bank['origin']),fft_padding_factor=4)
        live=(x>14000)&(x<52000);np.savetxt(out/(tag+'.tsv'),np.c_[x[live],y[live]],header='photon_cm dipole_strength_density')
        np.savez(target,correlation=correlation,times=times,origin=bank['origin'],nodes=points)
        row=dict(order_per_rotor=order,interpolation_nodes=len(points),partition_of_unity_error=partition_error,kernel_transpose_error=max_asymmetry,zero_time_strength=float(correlation[0].real),relative_zero_time_sum_rule_error=float(abs(correlation[0]-exact_strength)/exact_strength),profile=tag+'.tsv',elapsed_seconds=time.monotonic()-started)
        report['cases'].append(row);(out/(tag+'.json')).write_text(json.dumps(dict(report,case=row),indent=2)+'\n');print(row,flush=True)
    (out/'qualification.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
