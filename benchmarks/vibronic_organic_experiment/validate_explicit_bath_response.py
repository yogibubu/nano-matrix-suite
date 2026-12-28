"""Finite variational audit of the slow and leading bath-force responses.

Qualifies 24 low levels at zero bath temperature, independently on each PES.
It does not assign finite-temperature coupled bands to torsional levels.
"""
from pathlib import Path
import argparse,json,socket,time
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from matrix_dvr.sine_galerkin import sine_product_quadrature
from matrix_dvr.rigid_rotor_metric import RigidRotorMetric
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_trinity.periodic_bath_response import periodic_force_design,adiabatic_bath_response
from matrix_trinity.displaced_bath_validation import linear_bath_hamiltonian,adiabatic_oscillator_bands


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--active-counts',type=int,nargs='+',default=[96,160])
    p.add_argument('--quanta',type=int,nargs='+',default=[6,10])
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    out=a.root/'torsion-explicit-bath-44';out.mkdir(exist_ok=True)
    f=np.load(a.root/'torsion-bath-response-44/force-models.npz')
    frozen=json.loads((a.root/'torsion-frozen-44.json').read_text())
    fit=json.loads((a.root/'torsion-fit-40/fit-report.json').read_text())['states']['S0']
    plan=json.loads((a.root/'torsion-validation-refresh-proposal/proposal.json').read_text())
    ranking=json.loads((a.root/'torsion-bath-response-44/force-ranking.json').read_text())
    report=dict(host=socket.getfqdn(),new_electronic_jobs=0,temperature_K=0,
                low_levels=24,gates=dict(basis_excitation_cm=1.,basis_ground_cm=1.,eigen_residual_cm=1e-5),cases=[])
    offset=np.deg2rad([8.673265-37.07872,-8.670543+37.07931])
    for state in (0,1):
        source=a.root/('torsion-emission-44/S0-basis61.npz' if state==0 else 'torsion-thermal-sensitivity-44-basis61.npz')
        z=np.load(source);count=int(z['basis_count']) if 'basis_count' in z else 61
        # Axis tables avoid constructing a full grid-by-product-sine matrix.
        bounds=z['bounds'] if 'bounds' in z else np.tile(np.deg2rad([-75.,75.]),(2,1))
        axes=[sine_product_quadrature([wall],[count],[2*count+1]) for wall in bounds]
        points=np.stack(np.meshgrid(*[v['points'][:,0] for v in axes],indexing='ij'),axis=-1).reshape(-1,2)
        vectors=z['sine_coefficients'][:,:max(a.active_counts)]
        waves=np.einsum('ai,bj,ijk->abk',axes[0]['values'],axes[1]['values'],vectors.reshape(count,count,-1),optimize=True).reshape(len(points),-1)
        reference=(fit if state==0 else frozen)['observations'][0]
        b=_read_fchk_blocks(Path(reference['path']))
        rotor=RigidRotorMetric(np.asarray(b['Current cartesian coordinates']).reshape(-1,3),np.asarray(b['Real atomic weights'])*1822.888486209,tuple(tuple(v-1 for v in pair) for pair in plan['central_bonds']),tuple(tuple(v) for v in plan['rotating_atom_indices_zero_based']))
        native=points+(offset if state==0 else 0);G=rotor.fields(native)[0]
        coeff=f[f'coefficients{state}'];w=f[f'frequencies{state}'];order=f[f'order{state}']
        selected=np.array([r['index'] for r in ranking['states'][f'S{state}']['ranked_modes'] if r['cumulative_fraction']<.99]+[next(r['index'] for r in ranking['states'][f'S{state}']['ranked_modes'] if r['cumulative_fraction']>=.99)])
        slow=next(int(j) for j in order if j in selected and w[j]<300.);dominant=int(order[0])
        full=adiabatic_bath_response(native,coeff,w,selected_modes=selected,kinetic_cm=G)['total_cm']
        force=periodic_force_design(native)[0]@coeff
        for explicit in ([slow],[slow,dominant]):
            other=np.setdiff1d(selected,explicit)
            correction=adiabatic_bath_response(native,coeff,w,selected_modes=other,kinetic_cm=G)['total_cm']
            for na in a.active_counts:
                U=waves[:,:na];bare=np.diag(z['energies_cm'][:na]);base=bare+U.T@(correction[:,None]*U)
                adiabatic=bare+U.T@(full[:,None]*U);ea=eigh(adiabatic,eigvals_only=True,subset_by_index=(0,23))
                forces=np.array([U.T@(force[:,j,None]*U) for j in explicit])
                components=[adiabatic_bath_response(native,coeff,w,selected_modes=[j],kinetic_cm=G) for j in explicit]
                relax=U.T@(sum(x['relaxation_cm'] for x in components)[:,None]*U)
                bh=np.array([U.T@(x['born_huang_cm'][:,None]*U) for x in components])
                for cap in a.quanta:
                    name=f'S{state}-m'+ '_'.join(map(str,explicit))+f'-a{na}-q{cap}';target=out/(name+'.npz')
                    started=time.monotonic();H,occ=linear_bath_hamiltonian(base,forces,w[explicit],cap)
                    joint_adiabatic=adiabatic_oscillator_bands(base,relax,bh,w[explicit],occ[:,np.argsort(np.argsort(w[explicit]))],24)
                    if target.exists():
                        checkpoint=np.load(target);e=checkpoint['energies_cm'];v=checkpoint['vectors']
                    else:
                        e,v=eigsh(H,k=24,which='SA',tol=1e-10,v0=np.linspace(1,2,H.shape[0]));idx=np.argsort(e);e=e[idx];v=v[:,idx]
                    residual=np.linalg.norm(H@v-v*e,axis=0)
                    np.savez(target,energies_cm=e,vectors=v,adiabatic_energies_cm=joint_adiabatic,occupations=occ,explicit_modes=explicit,frequencies_cm=w[explicit],residual_cm=residual)
                    row=dict(state=f'S{state}',explicit_modes=explicit,frequencies_cm=w[explicit].tolist(),active_count=na,maximum_total_quanta=cap,dimension=H.shape[0],ground_cm=float(e[0]),adiabatic_ground_cm=float(ea[0]),ground_difference_cm=float(e[0]-ea[0]),maximum_first24_excitation_difference_cm=float(np.max(abs((e-e[0])-(joint_adiabatic-joint_adiabatic[0])))),eigen_residual_cm=float(residual.max()),elapsed_seconds=time.monotonic()-started)
                    (out/(name+'.json')).write_text(json.dumps(row,indent=2)+'\n');report['cases'].append(row);print(row,flush=True)
                    (out/'qualification.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'qualification.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
