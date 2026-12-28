"""All nineteen coupled SAMs on one coercive occupation-energy surface.

No PES calls, finite independent-mode reservoir or two-quanta tail completion.
The resident parallel REWL sampler and frozen observables are reused.
"""
from pathlib import Path
import argparse,pickle,json,sys,subprocess,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
OUT=ROOT/'docs/reports/ethane_full_occupation_20261102'

def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)

def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau
    from matrix_sentinel.occupation_regularization import radial_tangent_energies
    parser=argparse.ArgumentParser();parser.add_argument('--eta',type=float,default=.25);parser.add_argument('--measure',type=int,default=0);parser.add_argument('--adapt',type=int,default=1000000);parser.add_argument('--record-states',action='store_true');parser.add_argument('--sector',choices=['TS','reactant'],default='TS');args=parser.parse_args()
    out=OUT/(('reactant_' if args.sector=='reactant' else '')+'eta_'+str(args.eta).replace('.','p'));out.mkdir(parents=True,exist_ok=True)
    d=pickle.loads((ROOT/'ethane_kinetic_source/prepared_inputs.pickle').read_bytes())['inputs'][0];m=d['model'];T=d['T'];beta=1.438776877/T
    if args.sector=='reactant':
        from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
        from matrix_trinity.mixed_statistical import occupation_shells
        source=json.loads((ROOT/'docs/reports/ethane_local_torsion_rates_20261026/reactant_statistics.json').read_text())
        m=HDCPolynomialEnergy(source['zero_point_cm'],source['fundamentals_cm'],source['x_matrix_cm'])
        d=dict(d,maximum=5,states=np.array(list(occupation_shells(len(m.fundamentals_cm),5)),np.int64))
        if args.record_states:raise ValueError('Channel archive belongs to the transition-state sector')
    nu=m.fundamentals_cm;x=m.x_matrix_cm;a=nu-np.diag(x)
    fixed=radial_tangent_energies(d['states'],nu,x,eta=args.eta)
    exact=m.energies(d['states'])-m.zero_point_cm
    if max(abs(fixed-exact))>1e-8:raise ValueError('Acquired finite manifold would change')
    c=(1-2*args.eta)*a;Emax=45000.;cap=int(np.ceil(Emax/min(c)))+2
    path=out/'rewl_checkpoint.pickle';checkpoint=pickle.loads(path.read_bytes()) if path.exists() else None
    archive={}
    if args.record_states:
        if checkpoint is None or checkpoint['phase']!='frozen':raise ValueError('Concluded frozen measure required before recording channels')
        # Reuse the finished adaptive bias and its terminal states. Start a
        # separate frozen observable measurement, not a new adaptation.
        checkpoint['phase']='adaptive'
        path=out/'channel_measure_checkpoint.pickle'
        if path.exists():checkpoint=pickle.loads(path.read_bytes())
        records=out/'occupation_measure.pickle'
        if records.exists():archive=pickle.loads(records.read_bytes())
    def state_information(n):
        e=radial_tangent_energies(n,nu,x,eta=args.eta)
        linear=n@a;raw=n@nu+(n*(n-1))@np.diag(x)+.5*np.einsum('bi,ij,bj->b',n,x-np.diag(np.diag(x)),n)
        changed=raw < -args.eta*linear+linear
        if args.record_states:
            replicas=len(checkpoint['states']);windows=replicas//4
            groups=np.tile(np.repeat(np.arange(4),windows),len(n)//replicas)
            packed=np.column_stack([groups,n])
            rows,counts=np.unique(packed,axis=0,return_counts=True)
            for row,count in zip(rows,counts):
                key=tuple(map(int,row));archive[key]=archive.get(key,0)+int(count)
        weights=np.exp(-beta[None,:]*e[:,None]);high=n.sum(axis=1)>d['maximum']
        return np.stack([weights*high[:,None],weights*changed[:,None]],axis=-1)
    result=sample_integer_windowed_wang_landau(nu,x,inverse_temperatures=beta,max_total_quanta=cap,
        energy_bins=320,window_bins=64,ladders=4,overlap_fraction=.5,energy_max_cm=Emax,
        regularization_eta=args.eta,energy_tail_tolerance=1e-5,adaptation_steps=args.adapt,
        measurement_steps=args.measure,burn_in_steps=25000,target_log_modification_factor=.001,
        observable_stride=128,observables={'sector_weights':state_information},seed=921107,resume=checkpoint,
        partition_relative_standard_error=.005,multi_quantum_move_probability=.1)
    temporary=path.with_suffix('.tmp');temporary.write_bytes(pickle.dumps(result.checkpoint));temporary.replace(path)
    if args.record_states:
        records=out/'occupation_measure.pickle';temporary=records.with_suffix('.tmp');temporary.write_bytes(pickle.dumps(archive));temporary.replace(records)
    report=dict(result.diagnostics,temperatures_K=T,partition_sums=result.partition_sums,
        partition_standard_errors=result.partition_standard_error,mode_count=len(nu),mixed_pair_count=int(np.count_nonzero(np.triu(x,1))),
        acquired_finite_manifold_preserved=True,ground_ZPE_changed=False,new_PES_points=0,
        energy_definition='all-mode HDC quadratic field, ray-tangent coercive completion only when B/A < -eta',
        minimum_linear_lower_bound_cm=float(min(c)),occupation_cap=cap,
        source_sha256=hashlib.sha256((ROOT/'ethane_kinetic_source/prepared_inputs.pickle').read_bytes()).hexdigest())
    if result.diagnostics['measurement_complete']:
        prop=result.microcanonical_properties['sector_weights'];rho=result.diagnostics['density_of_states_by_ladder'];means=prop['mean_by_ladder'].real
        if np.any((rho>1e-10)&~np.all(np.isfinite(means),axis=(2,3))):raise ValueError('Unmeasured occupied bin')
        values=np.einsum('lb,lbtk->ltk',rho,np.nan_to_num(means))
        report['tail_partition_by_ladder']=values[:,:,0];report['regularized_partition_by_ladder']=values[:,:,1]
    label='channel_measure_' if args.record_states else ''
    (out/(label+'diagnostics.json')).write_text(json.dumps(report,default=serial,indent=2,allow_nan=True)+'\n')
    np.savez_compressed(out/(label+'density_of_states.npz'),energy_bin_edges_cm=result.energy_bin_edges_cm,density=result.density_of_states,partition=result.partition_sums,standard_errors=result.partition_standard_error)
    print(json.dumps(report,default=serial,indent=2),flush=True)

if __name__=='__main__':main()
