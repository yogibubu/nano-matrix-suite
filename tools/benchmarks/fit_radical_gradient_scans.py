#!/usr/bin/env python3
"""Fit the residual soft torsions and evaluate the withheld joint geometry.

Use existing ORACLE/ZAFF perception, analytic Cartesian forces, and the shared
Fourier fitter. Fixed-geometry cuts do not represent relaxed scan curves.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import socket
import numpy as np
from matrix_switch.rdkit_fallback import rdkit_reference_modules
from matrix_architect import build_zaff_seed_force_field
from matrix_architect.model import save_force_field
from matrix_architect.torsion_scan import (ZaffTorsionScanContext,fit_zaff_multicontext_torsion_fourier,
    audit_zaff_torsion_pair_observability)
from matrix_chem import Primitive,eval_primitives,primitive_b_matrix
from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime

BOHR=.529177210903
KJMOL=2625.4996394799

def torsion_tangent(model,quad,xyz):
    """Analytic fragment-rotation generator, normalized using the owner B row."""
    j,k=quad[1:3];seen={k};pending=[k]
    while pending:
        i=pending.pop()
        for a in model.GetAtomWithIdx(i).GetNeighbors():
            q=a.GetIdx()
            if {i,q}=={j,k}:continue
            if q not in seen:seen.add(q);pending.append(q)
    if j in seen or quad[0] in seen or quad[3] not in seen:
        raise ValueError('Scan requires a bridge central bond, not a ring-opening rotation')
    axis=xyz[k]-xyz[j];axis/=np.linalg.norm(axis)
    tangent=np.zeros_like(xyz);indices=sorted(seen)
    tangent[indices]=np.cross(axis,xyz[indices]-xyz[j])
    primitive=Primitive('dihedral',tuple(quad))
    normalization=float((primitive_b_matrix([primitive],xyz) @ tangent.reshape(-1)).item())
    if not np.isfinite(normalization) or abs(normalization)<1e-8:
        raise ValueError('Singular torsional generator')
    return tangent/normalization

def fit(root):
    if 'oracle' not in socket.gethostname().lower():raise RuntimeError('Oracle-only numerical analysis')
    Chem, _AllChem, _descriptors = rdkit_reference_modules()
    scope=json.loads((root/'gradient_scan_batch.json').read_text());out=[]
    for context in scope['contexts']:
        residue=context['residue'];folder=root/residue;population=folder/'population'
        population_data=json.loads((population/'population_data.json').read_text())
        # Population and Force jobs may use differently rotated Cartesian frames;
        # only rotation-invariant atom charges and bond orders are transferred.
        reference=json.loads((folder/'reference/point.json').read_text())
        xyz=np.array(reference['coordinates_angstrom']);n=len(xyz)
        field=build_zaff_seed_force_field(tuple(context['atoms']),xyz,population_data['cm5_charges'],
            mayer_bond_orders={(i,j):float(population_data['mayer_bond_orders'][i][j]) for i in range(n) for j in range(i+1,n)},
            charge=0,multiplicity=2,charge_source='PBE0/def2-SVP CM5, fixed reference',bond_order_source='PBE0/def2-SVP Mayer, fixed reference')
        save_force_field(folder/'baseline_zaff0.json',field)
        runtime=ZaffSeedDynamicsRuntime(field.metadata['diagonal_seed_model'])
        model=Chem.MolFromMolBlock((folder/'topology.mol').read_text(),sanitize=False,removeHs=False);Chem.GetSymmSSSR(model)
        primitives=[Primitive('dihedral',tuple(context['quads'][chi])) for chi in ('chi1','chi2')]
        rows=[]
        for p in context['points']:
            data=json.loads((folder/p['id']/'point.json').read_text());r=np.array(data['coordinates_angstrom'])
            result=runtime.evaluate(r)
            qm_torques=[];base_torques=[]
            for chi in ('chi1','chi2'):
                tangent=torsion_tangent(model,context['quads'][chi],r)
                qm_torques.append(float(np.asarray(data['gradient_hartree_per_bohr']).reshape(-1) @ tangent.reshape(-1)/BOHR))
                base_torques.append(float(result.gradient_hartree_per_bohr.reshape(-1) @ tangent.reshape(-1)/BOHR))
            rows.append(dict(id=p['id'],split=p['split'],qm_hartree=data['energy_hartree'],baseline_hartree=float(result.energy_hartree),
                phases_radian=eval_primitives(primitives,r).tolist(),qm_torques=qm_torques,baseline_torques=base_torques))
        training=[r for r in rows if r['split']=='training']
        origin=np.array(rows[0]['phases_radian'])
        candidates=origin+np.radians([(a,b) for a in (60,120,180,240,300) for b in (60,120,180,240,300)])
        audit=audit_zaff_torsion_pair_observability(
            [r['phases_radian'] for r in training], reference_phases_radian=origin,
            prediction_phases_radian=[r['phases_radian'] for r in rows if r['split']=='holdout'],
            candidate_phases_radian=candidates,harmonics=scope['harmonics'])
        # Numerical diagnostic fits are retained, never promoted when the
        # coupled response is not identified by training energies/gradients.
        corrections=[]
        for index,chi in enumerate(('chi1','chi2')):
            train=[r for r in rows if r['id']=='reference' or r['id'].startswith(chi+'_')]
            context_fit=ZaffTorsionScanContext(residue+'_'+chi,[r['phases_radian'][index] for r in train],
                [r['qm_hartree'] for r in train],[r['baseline_hartree'] for r in train],
                qm_torques_hartree_per_radian=[r['qm_torques'][index] for r in train],
                baseline_torques_hartree_per_radian=[r['baseline_torques'][index] for r in train])
            fit=fit_zaff_multicontext_torsion_fourier([context_fit],coordinate_scale_dq_dphi=1.,harmonics=scope['harmonics'])
            corrections.append(fit.correction)
        training=[r for r in rows if r['split']=='training']
        def correction(row):return sum(f.energy(row['phases_radian'][j]) for j,f in enumerate(corrections))
        offset=float(np.mean([r['qm_hartree']-r['baseline_hartree']-correction(r) for r in training]))
        baseline_offset=float(np.mean([r['qm_hartree']-r['baseline_hartree'] for r in training]))
        for row in rows:
            row['baseline_error_kj_mol']=(row['baseline_hartree']+baseline_offset-row['qm_hartree'])*KJMOL
            row['corrected_error_kj_mol']=(row['baseline_hartree']+offset+correction(row)-row['qm_hartree'])*KJMOL
        out.append(dict(residue=residue,accepted=False,
            fit_status='unidentified_mixed_response' if not audit.prediction_identified else 'requires_prediction_and_force_acceptance_tests',
            observability=asdict(audit),corrections=[f.to_dict() for f in corrections],offset_hartree=offset,
            baseline_offset_hartree=baseline_offset,points=rows,holdout=[r for r in rows if r['split']=='holdout'],
            baseline_state='Frozen population-assisted ZAFF0',reference_geometry_source=context['reference_geometry_source']))
    (root/'soft_dihedral_gradient_results.json').write_text(json.dumps(dict(scope=scope,results=out,
        interpretation='Two independent fixed-geometry torsional cuts per residue; one joint geometry excluded from fitting. Not a relaxed multi-backbone validation.'),indent=2)+'\n')
    for r in out:print(r['residue'],r['fit_status'],r['observability'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);a=p.parse_args();fit(a.directory.resolve())
