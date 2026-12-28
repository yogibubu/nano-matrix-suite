"""Cache exact native mean-response geometry and jets on mapped DVR nodes."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import os
import traceback
import numpy as np
from fit_three_hydrogen_surface import ROOT,BASE,save,design
from refine_three_hydrogen_surface import energy
from matrix_dvr.analytic_bath import AnalyticHarmonicBath,polynomial_basis
from matrix_dvr.coordinate_domains import TriangularGaussianDomain,surface_from_cartesian_jet_grid
from matrix_dvr.coordinate_grids import confined_dvr_grid
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart
from matrix_smith.response_path import AdiabaticResponseChart
from matrix_rovib.lam_rotation import read_lam_rotation_surface,write_lam_rotation_surface

REQUEST=Path(os.environ['FAM_RESPONSE_GRID_REQUEST']);request=json.loads(REQUEST.read_text())
OUT=BASE/request['output_directory']


def state(stage,**kw):
    row=dict(stage=stage,host=os.uname().nodename,updated_utc=datetime.now(timezone.utc).isoformat(),**kw)
    save(OUT/'status.json',row);print(json.dumps(row),flush=True)


def main():
    if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':
        raise RuntimeError('Remote numerical geometry work only')
    if request['schema']!='matrix.fam.response_grid_request.v1' or not OUT.resolve().is_relative_to(BASE.resolve()):
        raise ValueError('Unsupported or unscoped native response grid')
    data_path=BASE/'adiabatic_3D/bath_model.json';data_bytes=data_path.read_bytes();data=json.loads(data_bytes)
    bath_hash=hashlib.sha256(data_bytes).hexdigest()
    if request.get('bath_model_sha256')!=bath_hash:raise ValueError('Response model changed after grid request')
    if not data['qualified']:raise ValueError('Unqualified transverse response')
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'bath_model.json').write_bytes(data_bytes)
    bath=AnalyticHarmonicBath.from_dict(data['model'])
    parent=read_lam_rotation_surface(BASE/request['source_case']/'surface.npz')
    domain=TriangularGaussianDomain.from_dict(parent.metadata['domain']);coordinates=parent.coordinates
    if 'grid_shape' in request:
        sizes=request['grid_shape']
        if len(sizes)!=3 or any(not isinstance(n,int) or n<3 or n%2!=1 for n in sizes):
            raise ValueError('Three odd confined grid dimensions required')
        coordinates=tuple(confined_dvr_grid(-1.,1.,n) for n in sizes)
    shape=tuple(len(axis) for axis in coordinates)
    t=np.stack(np.meshgrid(*coordinates,indexing='ij'),axis=-1).reshape(-1,3)
    q,J=domain.evaluate(t);response=bath.evaluate(q)
    potential=json.loads((BASE/'analytic_fit_lowenergy/selected_potential.json').read_text())
    v=energy(potential,q)+response['energy_lowering']
    if not np.all(np.isfinite(v)) or v.min() < -1e-3:
        raise ValueError('Unstable analytic relaxed BO potential')
    cfg=np.load(ROOT/'DVR_NH2/chart.npz');definition=read_gic_definition_from_xyzin(ROOT/'DVR_NH2/smith.xyzin')
    chart=build_eckart_constrained_gic_chart(definition,cfg['reference_A'],cfg['masses_amu'],tolerance=1e-12,max_iterations=80)
    path=AdiabaticResponseChart(chart,definition,cfg['sonic_displacement_per_q'],data['active_modes'],data['bath_modes'],bath)
    xyz=[];active=[];transverse=[]
    for i,point in enumerate(q):
        try:jet=path.cartesian_jet(point,include_transverse=True)
        except ValueError as error:raise ValueError(f'Native mean-response chart failed at index {i}, q={point.tolist()}') from error
        xyz.append(jet['coordinates_angstrom']);active.append(jet['tangents'][:,:,:3]);transverse.append(jet['tangents'][:,:,3:].reshape(18,9))
        if i%500==0:state('building_native_mean_response',completed=i,total=len(q))
    xyz=np.array(xyz).reshape(shape+(6,3));active=np.array(active).reshape(shape+(6,3,3))
    transverse=np.array(transverse).reshape(shape+(18,9))
    tmp=OUT/'native_geometry.tmp.npz'
    np.savez_compressed(tmp,q=q,geometry_A=xyz,tangents_A_per_q=active,transverse_tangents_A_per_bath=transverse)
    tmp.replace(OUT/'native_geometry.npz')
    dipole=json.loads((BASE/'analytic_fit_lowenergy/dipole_model.json').read_text())
    mu=np.column_stack([design(q,part['powers'],np.array(dipole['scale']),(0,0,0))@part['coefficients'] for part in dipole['component_models']])
    derivatives=json.loads((BASE/'adiabatic_3D/dipole_bath_response.json').read_text())
    mub=np.stack([polynomial_basis(q,f['powers'],f['scale'])@np.array(f['coefficients']).T for f in derivatives['fields']],axis=1)
    mu+=np.einsum('ncj,nj->nc',mub,response['response'])
    mu=mu@np.array(dipole['frame_columns_in_chart']).T
    provenance=dict(domain=domain.to_dict(),grid_shape=list(shape),source_case=request['source_case'],
        bath_model_sha256=bath_hash,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        physical_path='Native ESALC-I analytic transverse mean response; all three odd coordinates independent',
        potential_scope='Relaxed BO only; isotope transverse ZPE and matched mixed correction assembled downstream',
        dipole_scope=derivatives['property_model'],new_QM_jobs=0)
    surface=surface_from_cartesian_jet_grid(coordinates,v.reshape(shape)*29979.2458,
        cfg['masses_amu'],xyz,active,coordinate_jacobian=J.reshape(shape+(3,3)),periodic=parent.periodic,
        labels=parent.labels,dipole_au=mu.reshape(shape+(3,)),metadata=provenance)
    write_lam_rotation_surface(OUT/'surface.npz',surface)
    save(OUT/'provenance.json',provenance)
    state('native_geometry_complete',new_QM_jobs=0)


if __name__=='__main__':
    try:main()
    except Exception as error:
        state('failed',error=str(error),traceback=traceback.format_exc());raise
