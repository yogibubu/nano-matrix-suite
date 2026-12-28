"""Finite VRC benchmark: existing DEGAUSS water versus its ZAFF Exp-PE recipe.

No electronic calculations, no new force-field parameters, no manual pivots.
Run only on a verified compute host. Existing output and quadrature caches
are reused. The source scalar electrostatic/radial owners remain independent
checks of the batched VRC evaluator.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time

for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_key,'1')


def verify_host():
    name = socket.getfqdn()
    mac = subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip() if os.uname().sysname == 'Darwin' else ''
    if name != 'oracle.sns.it' and mac != 'Mac Studio di Vincenzo':
        raise RuntimeError('Oracle or verified Mac Studio required')
    return dict(fqdn=name,computer_name=mac)


def save(path,payload):
    from matrix_core import atomic_json_write
    atomic_json_write(path,payload,allow_nan=False)


def prepare(root):
    import numpy as np
    from matrix_chem import preprocess_to_enriched_xyz,write_validation_section,read_oracle_sonic_contract
    from matrix_chem.geometry_alignment import kabsch_rotation
    from matrix_fragments import write_fragment_build_section
    from matrix_oracle import write_oracle_sonic_contract_from_xyzin
    from matrix_smith import write_gic_definition_from_oracle_contract,read_gic_definition_from_xyzin
    from matrix_zaff.rigid_water import rigid_water_model
    from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR
    from matrix_kinetics import compile_oracle_smith_surfaces
    from importlib.resources import files
    model = rigid_water_model()
    template_path = files('matrix_oracle').joinpath('data/examples/water_dimer.xyz')
    lines = template_path.read_text().splitlines()
    template = np.array([[float(v) for v in line.split()[1:4]] for line in lines[2:8]])
    body = model.reference_geometry_bohr()/ANGSTROM_TO_BOHR
    source = root/'water_dimer.xyz'
    target = root/'water_dimer.xyzin'
    if not target.exists():
        xyz=[]
        for index in (0,3):
            rotation = kabsch_rotation(body,template[index:index+3])
            xyz.extend(body@rotation+template[index])
        source.write_text('6\nDEGAUSS rigid geometry in the existing ORACLE dimer arrangement\n'+
            '\n'.join(s+' '+' '.join(f'{v:.16g}' for v in row)
                      for s,row in zip(('O','H','H')*2,xyz))+'\n')
        preprocess_to_enriched_xyz(source,target)
        write_fragment_build_section(target)
        write_validation_section(target)
    try:
        oracle = read_oracle_sonic_contract(target)
    except ValueError:
        write_oracle_sonic_contract_from_xyzin(target)
        oracle = read_oracle_sonic_contract(target)
    try:
        smith = read_gic_definition_from_xyzin(target)
    except ValueError:
        write_gic_definition_from_oracle_contract(target)
        smith = read_gic_definition_from_xyzin(target)
    masses = [15.99491461957,1.00782503223,1.00782503223]*2
    radii = list(args.radii)
    binding = compile_oracle_smith_surfaces(oracle,smith,masses,radii)
    payload = dict(coordinate_id=binding.coordinate_id,source_recipe=model.source_doi,
        coordinate_file_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        masses_amu=masses,radii_angstrom=radii,temperatures_kelvin=list(args.temperatures),
        **binding.provenance)
    save(root/'coordinates.json',payload)
    print(json.dumps(payload),flush=True)
    return binding


def tensor_flux(binding,source,fit,radius_index,temperatures,n_gauss,n_phi):
    """Independent product quadrature: Legendre cosines, periodic Euler angles.

    This never calls the VRC Sobol sample generator or its flux reducer.
    Memory scales with one orientation slice, not the five-dimensional grid.
    """
    import numpy as np
    from scipy.constants import atomic_mass,Boltzmann
    from scipy.special import logsumexp
    from scipy.spatial.transform import Rotation
    from numpy.polynomial.legendre import leggauss
    from matrix_kinetics.vrc_tst import HARTREE_J
    start=time.perf_counter()
    z,w = leggauss(n_gauss)
    phi = 2*np.pi*(np.arange(n_phi)+.5)/n_phi
    alpha,beta,gamma = np.meshgrid(phi,np.arccos(z),phi,indexing='ij')
    rotations = Rotation.from_euler('ZYZ',np.column_stack((alpha.ravel(),beta.ravel(),gamma.ravel()))).as_matrix()
    weights = np.broadcast_to(w[None,:,None]/(2*n_phi*n_phi),alpha.shape).ravel()
    fragments=binding.fragments
    facets=binding.surfaces[radius_index]
    masses=[sum(f.masses_amu)*atomic_mass for f in fragments]
    inverse_mass=1/masses[0]+1/masses[1]
    beta_t=HARTREE_J/(Boltzmann*np.asarray(temperatures))
    logs=np.full((2,len(temperatures)),-np.inf)
    count=0
    for index,facet in enumerate(facets):
        pa=np.asarray(facet.pivot_a_angstrom)
        pb=np.einsum('nij,j->ni',rotations,facet.pivot_b_angstrom)
        for zz,ww in zip(z,w):
            for angle in phi:
                n=np.array([np.sqrt(1-zz*zz)*np.cos(angle),np.sqrt(1-zz*zz)*np.sin(angle),zz])
                center=facet.radius_angstrom*n+pa-pb
                exposed=np.ones(len(rotations),bool)
                for other_index,other in enumerate(facets):
                    if index!=other_index:
                        distance=np.linalg.norm(center+np.einsum('nij,j->ni',rotations,other.pivot_b_angstrom)-other.pivot_a_angstrom,axis=1)
                        exposed &= distance>=other.radius_angstrom
                if not np.any(exposed):continue
                ca=np.cross(pa*1.e-10,n)
                cb=np.einsum('nji,nj->ni',rotations,np.cross(pb*1.e-10,n))
                metric=inverse_mass+ca@fragments[0].inverse_inertia@ca+np.einsum('ni,ij,nj->n',cb,fragments[1].inverse_inertia,cb)
                a=np.broadcast_to(fragments[0].coordinates_angstrom,(len(rotations),len(fragments[0].masses_amu),3))
                b=np.einsum('nij,aj->nai',rotations,fragments[1].coordinates_angstrom)+center[:,None,:]
                xyz=binding.original_atom_order(np.concatenate((a,b),axis=1)[exposed])
                for model_index,model in enumerate((source,fit)):
                    energy=model(xyz)
                    logvalue=-energy[:,None]*beta_t+.5*np.log(Boltzmann*np.array(temperatures)[None,:]*metric[exposed,None]/(2*np.pi))
                    logvalue+=np.log(weights[exposed,None]*ww/(2*n_phi))
                    contribution=(np.log(4*np.pi*(facet.radius_angstrom*1.e-10)**2*1.e6)
                        +logsumexp(logvalue,axis=0))
                    logs[model_index]=np.logaddexp(logs[model_index],contribution)
                count+=len(xyz)
    return dict(n_gauss=n_gauss,n_phi=n_phi,configurations_per_potential=count,
        rates_cm3_molecule_s=np.exp(logs).tolist(),elapsed_seconds=time.perf_counter()-start)


def summarize(root,plan_id,reports,temperatures,radii):
    import csv
    import numpy as np
    rows=[]
    max_quadrature=0.;max_tensor=0.
    for t,temperature in enumerate(temperatures):
        indices=[report['selected_indices'][t] for report in reports]
        tensor=[];tensor_changes=[]
        for model_index,index in enumerate(indices):
            high=json.loads((root/f'tensor-{plan_id}-radius-{index}-16-24.json').read_text())
            low=json.loads((root/f'tensor-{plan_id}-radius-{index}-12-18.json').read_text())
            value=high['rates_cm3_molecule_s'][model_index][t]
            tensor.append(value)
            tensor_changes.append(abs(low['rates_cm3_molecule_s'][model_index][t]/value-1))
        numerical=[abs(report['rates_cm3_molecule_s'][t]/reference-1)
                   for report,reference in zip(reports,tensor)]
        max_quadrature=max(max_quadrature,*numerical)
        max_tensor=max(max_tensor,*tensor_changes)
        rows.append(dict(temperature_K=temperature,source_distance_A=radii[indices[0]],
            exppe_distance_A=radii[indices[1]],source_qmc_rate=reports[0]['rates_cm3_molecule_s'][t],
            exppe_qmc_rate=reports[1]['rates_cm3_molecule_s'][t],source_tensor_rate=tensor[0],
            exppe_tensor_rate=tensor[1],exppe_change_percent=100*(tensor[1]/tensor[0]-1),
            maximum_qmc_tensor_difference_percent=100*max(numerical),
            maximum_tensor_refinement_percent=100*max(tensor_changes)))
    report=dict(qualified=all(p['converged'] and not any(p['boundary_optima']) for p in reports)
        and max_quadrature<=.002 and max_tensor<=.0001,
        maximum_qmc_tensor_relative_difference=max_quadrature,
        maximum_tensor_refinement_relative_difference=max_tensor,rows=rows,
        radii_angstrom=radii,plan_id=plan_id,new_electronic_jobs=0,
        timing_scope='resumable search including cached geometric energies; not an uncached timing benchmark',
        physical_scope='flux for the frozen ORACLE H-bond contact; no stabilization or recrossing correction')
    save(root/f'summary-{plan_id}.json',report)
    with (root/f'rates-{plan_id}.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.8),layout='constrained')
    colors=['#267373','#c66c36','#5f4a8b']
    for t,(temperature,color) in enumerate(zip(temperatures,colors)):
        for model_index,report_model in enumerate(reports):
            values=np.array([record['rates_cm3_molecule_s'][t] for record in report_model['pilot']])
            axes[0].semilogy(radii,values*1.e9,color=color,ls='-' if model_index==0 else '--',
                label=f'{temperature:g} K' if model_index==0 else None)
    axes[0].set(xlabel='ORACLE contact surface distance / Å',ylabel=r'Positive flux / $10^{-9}$ cm$^3$ molecule$^{-1}$ s$^{-1}$')
    axes[0].legend(frameon=False,title='Solid: DEGAUSS; dashed: Exp-PE',fontsize=8,title_fontsize=8)
    axes[1].plot(temperatures,[row['exppe_change_percent'] for row in rows],'o-',color='#267373')
    axes[1].set(xlabel='Temperature / K',ylabel='Exp-PE change in variational flux / %')
    axes[1].axhline(0,color='.7',lw=.7)
    fig.savefig(root/f'flux-{plan_id}.png',dpi=170)
    fig.savefig(root/f'flux-{plan_id}.pdf')
    plt.close(fig)
    print('SUMMARY',json.dumps(report),flush=True)


def run(root):
    import numpy as np
    from matrix_kinetics.vrc_workflow import RigidWaterDimerInteraction,check_rigid_motion_invariance
    from matrix_zaff.rigid_water import RigidWaterMicrosolvation
    from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR
    host=verify_host()
    root.mkdir(parents=True,exist_ok=True)
    binding=prepare(root)
    if args.prepare_only:return
    temperatures=list(args.temperatures)
    plan_id=hashlib.sha256(json.dumps([args.radii,temperatures,'assigned-temperature-production.v1']).encode()).hexdigest()[:12]
    potentials=[RigidWaterDimerInteraction('degauss-reference'),RigidWaterDimerInteraction('exp-pe')]
    probe=np.array(binding.smith_definition.reference_coordinates_angstrom)[None]
    checks=[check_rigid_motion_invariance(p,probe) for p in potentials]
    owner=RigidWaterMicrosolvation(2,pair_switch_angstrom=90.,pair_cutoff_angstrom=100.)
    scalar=owner.energy(probe[0]*ANGSTROM_TO_BOHR)
    checks.append(dict(scalar_zaff_owner_energy_hartree=scalar,
                       batch_difference_hartree=float(potentials[1](probe)[0]-scalar)))
    reports=[]
    for potential in potentials:
        report_path=root/f'{potential.radial_model}_search-{plan_id}.json'
        start=time.perf_counter()
        if report_path.exists():
            report=json.loads(report_path.read_text())
            if report['potential_id']!=potential.potential_id or report['coordinate_id']!=binding.coordinate_id:
                raise ValueError('saved benchmark belongs to another model')
        else:
            engine=binding.engine(potential,potential_id=potential.potential_id,rotationally_invariant=True,
                cache_directory=root/f'cache-{potential.radial_model}',batch_size=4096)
            report=engine.variational_search(binding.surfaces,temperatures,seed=109,
                min_power=9,max_power=15,replicates=8,relative_tolerance=.02,
                production_settings=dict(min_power=12,max_power=18,relative_tolerance=.002))
            report.update(potential_id=potential.potential_id,coordinate_id=binding.coordinate_id,
                elapsed_seconds=time.perf_counter()-start)
            report=json.loads(json.dumps(report,default=lambda v:asdict(v)))
            save(report_path,report)
        print('SEARCH',potential.radial_model,report['selected_indices'],report['rates_cm3_molecule_s'],
              'converged',report['converged'],'seconds',report['elapsed_seconds'],flush=True)
        reports.append(report)
    result=dict(host=host,coordinate_id=binding.coordinate_id,checks=checks,searches=reports,
                temperatures_kelvin=temperatures,radii_angstrom=args.radii,new_electronic_jobs=0,
                source_model=potentials[0].water.source_doi,
                scope='rigid-water entrance flux for the ORACLE-selected contact; not stabilized dimer formation')
    save(root/f'benchmark-{plan_id}.json',result)
    for i in sorted(set(reports[0]['selected_indices']+reports[1]['selected_indices'])):
        for n_gauss,n_phi in ((8,12),(12,18),(16,24)):
            target=root/f'tensor-{plan_id}-radius-{i}-{n_gauss}-{n_phi}.json'
            if not target.exists():
                report=tensor_flux(binding,*potentials,i,temperatures,n_gauss,n_phi)
                save(target,report)
                print('tensor',i,n_gauss,n_phi,report,flush=True)
    summarize(root,plan_id,reports,temperatures,args.radii)
    print('BENCHMARK COMPLETE',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--radii',type=float,nargs='+',default=[4.5,4.75,5.,5.25,5.5,5.75,6.,6.25,6.5,7.,8.])
    parser.add_argument('--temperatures',type=float,nargs='+',default=[200.,300.,500.])
    args=parser.parse_args()
    verify_host()
    run(args.output.resolve())
