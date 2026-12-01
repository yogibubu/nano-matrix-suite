"""Pointwise molecular rotational-tensor validation from frozen QC geometries.

Uses the exact one-mode limit of VSCF and the production property contraction.
It does not assert convergence of the complete formic-acid-dimer n-mode model.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from matrix_gf import contract_one_mode_anharmonic_ground_states,anharmonic_channel_operators
from matrix_smith.curvilinear_tunneling import mass_eckart_align
from matrix_rovib.qcent import inertia_tensor_amuA2
from matrix_rovib.vscf_tensors import prepare_vscf_tensor_fields,contract_vscf_tensor_fields

ROOT=Path(__file__).resolve().parents[3]


def nonconfining_images(coefficients,powers,frequencies):
    """Inspect the full potential, including the positive harmonic quadratic."""
    coefficients=np.asarray(coefficients,float);frequencies=np.asarray(frequencies,float)
    maximum=max(2,max(p[0] for p in powers))
    total=np.zeros((len(frequencies),maximum+1));total[:,2]=.5*frequencies
    for index,power in enumerate(powers):total[:,power[0]]+=coefficients[:,index]
    degree=np.array([np.flatnonzero(row)[-1] if np.any(row) else 0 for row in total])
    leading=total[np.arange(len(total)),degree]
    bad=(degree<2)|(degree%2!=0)|(leading<=0)
    return bad,degree,leading


def qualify(out):
    input_path=Path(__file__).with_name('tensor_inputs.json')
    bundle=json.loads(input_path.read_text())
    plan,surfaces=bundle['plan'],bundle['surfaces']
    masses=np.asarray(plan['masses_amu']);points=np.asarray(plan['path_coordinates_sqrt_amu_angstrom'])
    origin=np.asarray(bundle['reference_geometry_angstrom'])
    origin=origin-np.sum(masses[:,None]*origin,axis=0)/sum(masses)
    reports=[]
    for declaration,component in zip(plan['components'],surfaces['components'],strict=True):
        coefficients=np.asarray(component['coefficients_cm-1']);powers=component['powers']
        # An odd highest power or negative leading even term has no variational
        # ground-state limit. Reject the model rather than choose a basis cutoff.
        bad,degree,leading=nonconfining_images(coefficients,powers,declaration['frequencies_cm-1'])
        mode=declaration['transverse_mode_one_based']
        if np.any(bad):
            reports.append(dict(mode_one_based=mode,qualified=False,
                reason='supplied one-mode polynomial is unbounded at some path images',
                negative_leading_coefficient_path_indices=np.flatnonzero(leading<0).tolist(),
                nonconfining_path_indices=np.flatnonzero(bad).tolist(),
                leading_powers=degree.tolist(),leading_coefficients_cm=leading.tolist()))
            continue
        samples=[s for s in plan['samples'] if s['component']==declaration['component']]
        q=np.array(sorted({s['dimensionless_transverse_coordinates'][0] for s in samples}))
        raw=[]
        for index in range(len(points)):
            rows=sorted((s for s in samples if s['path_index']==index),
                key=lambda s:s['dimensionless_transverse_coordinates'][0])
            tensors=[]
            for sample in rows:
                xyz=mass_eckart_align(np.asarray(sample['geometry_angstrom']),origin,masses)
                xyz-=np.sum(masses[:,None]*xyz,axis=0)/sum(masses)
                tensors.append(505379.0090099937*np.linalg.inv(inertia_tensor_amuA2(masses,xyz)))
            raw.append(tensors)
        raw=np.asarray(raw);degree=4;words=np.arange(degree+1)
        design=q[:,None]**words
        tensor_coeff=np.asarray([np.linalg.lstsq(design,r.reshape(len(q),-1),rcond=None)[0].reshape(degree+1,3,3) for r in raw])
        fitted=np.einsum('qt,ptij->pqij',design,tensor_coeff)
        # This pointwise field producer intentionally retains the original,
        # nonuniform path images. No artificial active coordinate or DVR grid.
        field=SimpleNamespace(grid_shape=(len(points),),dimension=1,spin_tensor_surfaces_MHz={})
        specification=dict(frequencies_cm=np.array(declaration['frequencies_cm-1'])[:,None],tensor_surfaces={
            'R_MHz':dict(coefficients=tensor_coeff,active_powers=np.zeros((degree+1,0),int),
                contracted_powers=words[:,None],coefficient_frame='reference',reference='absolute')})
        fields,references,moment_words=prepare_vscf_tensor_fields(field,specification)
        records=[];old=None
        for quanta in (8,12,16,20,24):
            correction,vectors=contract_one_mode_anharmonic_ground_states(coefficients,powers,
                declaration['frequencies_cm-1'],maximum_quanta=quanta)
            operators=anharmonic_channel_operators(moment_words,np.arange(quanta+1)[:,None])
            moments=np.einsum('pi,kij,pj->pk',vectors,operators,vectors)[:,None,:]
            value=contract_vscf_tensor_fields(field,fields,references,np.empty((1,0)),
                dict(powers=moment_words,expectations=moments))['R_MHz']
            records.append(dict(maximum_quanta=quanta,maximum_tensor_change_MHz=None if old is None else float(np.max(abs(value-old))),
                zpe_correction_cm=correction.tolist(),contracted_rotational_tensor_MHz=value.tolist()))
            old=value
        harmonic=raw[:,np.flatnonzero(q==0)[0]]
        reports.append(dict(mode_one_based=mode,qualified=records[-1]['maximum_tensor_change_MHz']<1e-4,
            tensor_component_tolerance_MHz=1e-4,path_coordinates_sqrt_amu_angstrom=points.tolist(),
            property_fit_degree=degree,maximum_property_fit_error_MHz=float(np.max(abs(fitted-raw))),
            equilibrium_path_tensor_MHz=harmonic.tolist(),
            maximum_averaging_correction_MHz=float(np.max(abs(value-harmonic))),
            basis_checks=records,
            scope='numerical one-mode tensor contraction only; no complete n-mode, path-grid or QC model-accuracy certification'))
    result=dict(schema='matrix.lock.molecular_tensor_data_qualification.v1',molecule='DCOOH-HCOOH',
        electronic_model=surfaces['electronic_model'],coordinate_frame='SMITH mass-Eckart aligned common frame',
        covariance_available=False,source_sha256=bundle['source_sha256'],
        snapshot_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
        modes=reports,complete_nmode_qualified=False,
        complete_nmode_reason='negative quartic leading coefficients in supplied modes; existing data cannot substantiate a variational ground-state limit',
        scope='actual frozen QC geometries, masses and anharmonic energies; no fabricated QM covariance or tensor samples')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(modes=[dict(mode=m['mode_one_based'],qualified=m['qualified'],
        reason=m.get('reason'),change=m.get('basis_checks',[{}])[-1].get('maximum_tensor_change_MHz')) for m in reports],
        complete_nmode_qualified=False)),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();qualify(args.out)
