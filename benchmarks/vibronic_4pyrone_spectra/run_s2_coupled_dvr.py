"""Variational S2 inversion plus two measured quadratic transverse responses.

This is a declared three-coordinate constrained model, not an all-mode optical
spectrum. Existing analytic fields, physical metric and sine DVR are reused.
"""
import hashlib
import json
from pathlib import Path
import resource
import socket
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_chem.primitive_coordinates import Primitive, eval_primitive
from matrix_dvr.affine_periodic import AffinePeriodicHermiteSurface
from matrix_dvr.response_bath import PeriodicResponseQuadraticBath
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_dvr.full_metric import cartesian_affine_rotation_metric_grid, cartesian_internal_rotation_metric

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')


def save(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    base=ROOT/'coupled-block';out=base/'variational-v1';out.mkdir(exist_ok=True)
    if not json.loads((base/'bath-fit.json').read_text())['passed']:
        raise ValueError('Transverse held-out qualification required')
    scalar_path=ROOT/'inversion-cut/periodic-inversion-fit-v3/periodic_surface.json'
    bath_path=base/'bath-field.json'
    scalar=AffinePeriodicHermiteSurface.from_dict(json.loads(scalar_path.read_text()))
    bath=PeriodicResponseQuadraticBath.from_dict(json.loads(bath_path.read_text()))
    chart=np.load(base/'chart.npz');origin=chart['origin_angstrom'];m=chart['masses_amu']
    D=chart['transform_angstrom'].reshape(len(m),3,3)
    provenance=json.loads((ROOT/'inversion-cut/coordinate-provenance-v2.json').read_text())
    primitive=Primitive('dihedral',tuple(i-1 for i in provenance['atoms_1based']))
    def angles(t):
        return np.array([np.angle(np.exp(1j*(eval_primitive(primitive,origin+v*D[:,:,0])
                         -provenance['planar_angle_radian']))) for v in t])
    def sample(t):
        a=angles(t)
        v=scalar.evaluate((a-provenance['reference_displacement_radian'])[:,None],allow_extrapolation=True)
        f=bath.evaluate(a[:,None],derivatives=False)
        return v,f
    nodes=np.linspace(-4.,4.,2001);potential,fields=sample(nodes)
    lower=potential-fields['energy_lowering']
    minima=np.flatnonzero((lower[1:-1]<lower[:-2])&(lower[1:-1]<lower[2:]))+1
    shape=dict(grid_size=len(nodes),minima_t=nodes[minima].tolist(),minimum_energy_cm=float(lower.min()),
        maximum_mean_displacement=np.max(abs(fields['response']),axis=0).tolist(),
        minimum_transverse_curvature_cm=float(np.linalg.eigvalsh(fields['hessian']).min()))
    save(base/'conditional-shape.json',shape)
    if len(minima)!=2 or lower.min() < -5:
        raise ValueError('Conditional relaxation creates an extra/deep well; variational jobs not launched')
    checks=np.array([[0.,0.,0.],[1.,.2,-.3],[-1.5,-.1,.4]])
    fast=cartesian_affine_rotation_metric_grid(origin,m,D,checks)
    exact=[cartesian_internal_rotation_metric(origin+np.einsum('ias,s->ia',D,q),m,D,
        np.zeros(D.shape+(3,))) for q in checks]
    metric_error=float(abs(fast['kinetic_cm']-np.array([r['kinetic_cm'] for r in exact])).max())
    volume_error=float(abs(fast['log_volume_gradient']-np.array([r['log_volume_gradient'] for r in exact])).max())
    if max(metric_error,volume_error)>1e-9:
        raise ValueError('Batched affine metric differs from existing scalar analytic owner')
    source_hashes={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in (scalar_path,bath_path,base/'chart.npz')}
    manifest=dict(model='periodic scalar cut plus two conditional harmonic odd bath coordinates',
        source_hashes=source_hashes,memory_gb=128,BLAS_threads=4,new_electronic_points=0,
        analytic_model_continuation=True,unmeasured_transverse_higher_terms='omitted model terms',
        complete_internal_rotation_metric=True,physical_volume_connection=True,
        scope='three constrained coordinates; remaining directions clamped; not an optical spectrum or all-mode VCI',
        metric_owner_comparison=dict(maximum_kinetic_error_cm=metric_error,maximum_volume_gradient_error=volume_error))
    manifest_path=out/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:
        raise ValueError('Existing checkpoint model changed')
    save(manifest_path,manifest)
    constant=sample(np.array([1.]))[1]['hessian'][0]
    runs=[]
    controls=[('constant-bath',0.,3.,4.,(32,8,8),(80,20,20)),
        ('coupled-small',1.,3.,4.,(32,8,8),(80,20,20)),
        ('coupled-medium',1.,3.,4.,(40,10,10),(96,24,24)),
        ('coupled-wide',1.,3.5,5.,(48,12,12),(112,28,28)),
        ('coupled-refined',1.,3.5,5.,(56,14,14),(128,32,32)),
        ('coupled-domain6',1.,4.,6.,(64,16,16),(144,36,36)),
        ('coupled-domain7',1.,4.,7.,(72,18,18),(160,40,40)),
        ('coupled-quadrature',1.,4.,7.,(72,18,18),(192,44,44))]
    for name,strength,wall,transverse,count,quadrature in controls:
        record=out/(name+'.json')
        if record.exists():
            runs.append(json.loads(record.read_text()));continue
        save(out/'progress.json',dict(status='running',current=name,completed=len(runs),total=len(controls),runs=runs))
        start=perf_counter();cache={}
        def metric_fields(q):
            key=(q.shape,q.tobytes())
            if key not in cache:cache[key]=cartesian_affine_rotation_metric_grid(origin,m,D,q)
            return cache[key]
        def potential_field(q):
            unique,inverse=np.unique(q[:,0],return_inverse=True);v,f=sample(unique)
            g=strength*f['force'][inverse]
            H=(1-strength)*constant+strength*f['hessian'][inverse]
            b=q[:,1:]
            return v[inverse]+np.einsum('pi,pi->p',g,b)+.5*np.einsum('pi,pij,pj->p',b,H,b)
        operator=CurvilinearSineDVR([[-wall,wall],[-transverse,transverse],[-transverse,transverse]],count,quadrature,
            lambda q:metric_fields(q)['kinetic_cm'][:,:3,:3],
            lambda q:metric_fields(q)['log_volume_gradient'],potential_field)
        preparation=perf_counter()-start
        solution=operator.solve(levels=4,tolerance=1e-9,maximum_iterations=5000)
        waves=operator.quadrature_wavefunctions(solution['eigenvectors'])
        edge=np.any(abs(operator.points)>np.array([wall,transverse,transverse])[None]*.9,axis=1)
        probability=np.sum(abs(waves[edge])**2,axis=0)
        energies=solution['energies_cm']
        row=dict(name=name,basis_counts=list(count),quadrature=list(quadrature),dimension=int(np.prod(count)),
            wall_t=wall,transverse_wall=transverse,coupling_scale=strength,
            energies_cm=energies.tolist(),excitation_energies_cm=(energies-energies[0]).tolist(),
            maximum_residual_cm=float(max(solution['residuals_cm'])),
            probability_outer_ten_percent=probability.tolist(),
            preparation_seconds=preparation,total_seconds=perf_counter()-start)
        np.savez_compressed(out/(name+'.npz'),**{k:v for k,v in solution.items() if k!='diagnostics'})
        save(record,row);runs.append(row)
        print(json.dumps(row),flush=True)
        cache.clear()
        del operator,solution,waves
    save(out/'progress.json',dict(status='completed',completed=len(runs),total=len(controls),runs=runs))
    lookup={row['name']:row for row in runs}
    increment=lambda a,b:(np.array(lookup[a]['energies_cm'])-np.array(lookup[b]['energies_cm']))
    result=dict(manifest=manifest,conditional_shape=shape,runs=runs,
        final_energy_increment_cm=(np.array(runs[-1]['energies_cm'])-runs[-2]['energies_cm']).tolist(),
        wide_basis_increment_cm=increment('coupled-refined','coupled-wide').tolist(),
        last_domain_increment_cm=increment('coupled-domain7','coupled-domain6').tolist(),
        last_quadrature_increment_cm=increment('coupled-quadrature','coupled-domain7').tolist(),
        constant_to_coupled_small_interval_change_cm=float(runs[1]['excitation_energies_cm'][1]-runs[0]['excitation_energies_cm'][1]),
        first_interval_cm=float(runs[-1]['excitation_energies_cm'][1]),
        first_two_levels_basis_stable_1cm=bool(max(abs(increment('coupled-refined','coupled-wide')[:2]))<1.),
        first_two_levels_domain_stable_1cm=bool(max(abs(increment('coupled-domain7','coupled-domain6')[:2]))<1.))
    save(out/'result.json',result)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
