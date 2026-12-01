#!/usr/bin/env python3
"""Qualify explicit n/sigma/pi posthoc channels and molecular sigma cross-validation."""
from __future__ import annotations
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path
import shutil
from compare_tda_orbital_references import (
    ROOT,np,GFN2Calculator,grimme_xtb_stda,sha,atomic_multipole_integrals,
    _cartesian_basis_functions,describe,
)
from qualify_tda_angular_holdout import metrics
from matrix_gfn2 import (
    GFN2OrbitalBasis,GFN2OrbitalState,ClosedShellSTDAResult,TDAAngularCorrectionParameters,
    TDAThreeChannelCorrectionParameters,correct_tda_three_channel_vertical_energies,
    correct_tda_vertical_energies,correct_pi_star_three_channel_vertical_energies,nonbonding_source_weights,
)
from matrix_gfn2.sf_tda import HARTREE_TO_EV as EV

N_DELTA=6.545663990650025
PI_DELTA=5.386182130919213


def fit_sigma(rows):
    # Fit only the explicit sigma endpoint. n and pi endpoints stay frozen.
    fraction=np.array([1-r['pi_pi_weight'] for r in rows])
    residual=np.array([r['reference_ev']-r['raw_ev']-r['pi_pi_weight']*PI_DELTA for r in rows])
    if not len(rows) or float(fraction@fraction)<1e-12:
        raise ValueError('insufficient sigma calibration support')
    return float(fraction@residual/(fraction@fraction))


def synthetic_checks(params):
    metric=np.eye(6)
    for axis in range(3):metric[axis,axis+3]=metric[axis+3,axis]=.2
    x,y,z=np.eye(3)
    c=np.column_stack((np.r_[y,y]/np.sqrt(2.4),np.r_[y,-y]/np.sqrt(1.6),
                       np.r_[x,-x]/np.sqrt(1.6),np.r_[z,-z]/np.sqrt(1.6)))
    e=np.array([-.5,.1,.2,.3])
    basis=GFN2OrbitalBasis(np.repeat([0,1],3),np.tile([2,3,4],2),np.arange(7),np.ones(6),np.ones(6),np.eye(6))
    state=GFN2OrbitalState('SYNTHETIC-THREE-CHANNEL',np.array([6,6]),np.array([[0.,0.,0.],[0.,0.,2.5]]),
        metric,metric@(c*e)@c.T@metric,c,e,np.array([1.,0.,0.,0.]),np.array([1.,0.,0.,0.]),np.repeat([0,1],3),('p',)*6,basis,-1.,2,0,1)
    raw=ClosedShellSTDAResult(np.array([.1,.2,.3,.4]),np.vstack((np.eye(3),[.6,.8,0.])),
        np.zeros(3,dtype=int),np.array([1,2,3]),3,0,np.zeros(4),True,'synthetic',1,state.model_id,False)
    result=correct_tda_three_channel_vertical_energies(state,raw,parameters=params,non_pi_n_weights=np.array([0.,1.,0.]))
    expected=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.],[.64,0.,.36]])
    err=float(np.max(np.abs(result.channel_weights-expected)))
    rotation,_=np.linalg.qr(np.array([[.3,-.8,.2],[.4,.1,-.7],[.6,.2,.3]]));block=np.kron(np.eye(2),rotation)
    moved=replace(state,coordinates_bohr=state.coordinates_bohr@rotation.T+[2.,-3.,4.],
        overlap=block@metric@block.T,coefficients=block@c,fock=block@state.fock@block.T)
    rotated=correct_tda_three_channel_vertical_energies(moved,raw,parameters=params,non_pi_n_weights=np.array([0.,1.,0.]))
    rotation_error=float(np.max(np.abs(rotated.corrections_ev-result.corrections_ev)))
    equal=replace(params,sigma_to_pi_star_ev=params.n_to_pi_star_ev)
    collapsed=correct_tda_three_channel_vertical_energies(state,raw,parameters=equal,non_pi_n_weights=.37)
    old=correct_tda_vertical_energies(state,raw,parameters=TDAAngularCorrectionParameters(equal.n_to_pi_star_ev,equal.pi_to_pi_star_ev))
    collapse_error=float(np.max(np.abs(collapsed.corrections_ev-old.corrections_ev)))
    requested=correct_tda_three_channel_vertical_energies(state,raw,parameters=params,
        non_pi_n_weights=np.broadcast_to([0.,1.,0.],raw.amplitudes.shape),state_indices=(3,1))
    identity=float(np.max(np.abs((result.corrected_excitation_energies_hartree-result.original_excitation_energies_hartree)*EV-result.corrections_ev)))
    source_projection=nonbonding_source_weights(state,state.coefficients[:,[0]])
    projection_error=float(np.max(np.abs(source_projection-np.array([1.,0.,0.,0.]))))
    invalid_rejected=False
    try:correct_tda_three_channel_vertical_energies(state,raw,parameters=params,non_pi_n_weights=1.1)
    except ValueError:invalid_rejected=True
    if max(err,rotation_error,collapse_error,identity,projection_error)>1e-10 or not invalid_rejected or requested.state_indices.tolist()!=[3,1]:
        raise RuntimeError('three-channel interpolation consistency failed')
    return dict(channel_weight_max_error=err,nonbonding_subspace_projection_max_error=projection_error,rotation_translation_max_error_ev=rotation_error,
        equal_n_sigma_reproduces_two_channel_max_error_ev=collapse_error,energy_identity_max_error_ev=identity,
        invalid_source_weights_rejected=invalid_rejected,requested_root_order_preserved=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--holdout',type=Path,default=ROOT/'docs/reports/tda_angular_holdout_20261021')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--quest-root',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    initial=json.loads((args.holdout/'holdout.json').read_text())
    sigma_rows=[r for r in initial['rows'] if r['family']=='spi']
    calibration_molecules=sorted({r['system'] for r in sigma_rows})
    sigma_delta=fit_sigma(sigma_rows)
    params=TDAThreeChannelCorrectionParameters(N_DELTA,sigma_delta,PI_DELTA)
    doc=dict(schema='matrix.tda.three_channel_qualification.v1',parameters=asdict(params),
        source_character_policy='npi targets: declared non-pi n weight 1; spi and ppi targets: 0. Scientific source annotations, not automatic n/sigma recognition.',
        sigma_calibration_molecules=calibration_molecules,previous_holdout_sha256=sha(args.holdout/'holdout.json'),
        driver_sha256=sha(__file__),module_sha256=sha(ROOT/'packages/matrix-gfn2/src/matrix_gfn2/tda_three_channel_correction.py'),
        synthetic_checks=synthetic_checks(params),rows=[],sigma_cross_validation=[])
    for case in initial['cases']:
        name=case['system'];lines=(args.holdout/name/'geometry.xyz').read_text().splitlines()
        rr=[r.split() for r in lines[2:2+int(lines[0])]]
        state=GFN2Calculator(tuple(r[0] for r in rr),charge=case['charge'],temperature_kelvin=0.).evaluate(
            np.array([[float(x) for x in r[1:4]] for r in rr]),retain_orbitals=True,compute_bond_orders=False,compute_cm5=False).orbital_state
        raw=grimme_xtb_stda(state,roots=100000,spectral_range_ev=12.)
        for r in [r for r in initial['rows'] if r['system']==name]:
            n_weight=1. if r['family']=='npi' else 0.
            indices=(r['root']-1,)
            result=correct_tda_three_channel_vertical_energies(state,raw,parameters=params,non_pi_n_weights=n_weight,state_indices=indices)
            automatic=correct_pi_star_three_channel_vertical_energies(state,raw,parameters=params,non_pi_n_weights=n_weight,state_indices=indices)
            if (automatic.correction is not None)!=r['automatic_eligible']:
                raise RuntimeError('three-channel API changed acceptor eligibility')
            if automatic.correction is not None and not np.array_equal(automatic.correction.corrected_excitation_energies_hartree,result.corrected_excitation_energies_hartree):
                raise RuntimeError('automatic gating changed three-channel energies')
            row=dict(r)
            row['two_channel_corrected_ev']=r['corrected_ev']
            row['corrected_ev']=float(result.corrected_excitation_energies_hartree[0]*EV)
            row['error_ev']=row['corrected_ev']-row['reference_ev']
            row['automatic_corrected_ev']=row['corrected_ev'] if r['automatic_eligible'] else None
            row['channel_weights_n_sigma_pi']=result.channel_weights[0].tolist()
            row['sigma_training_molecule']=name in calibration_molecules
            doc['rows'].append(row)
    # The remaining distinct QUEST molecule with a pure spi target is reserved
    # as a genuine sigma holdout; it never enters the endpoint fit or folds.
    folder=args.output/'HSiF';folder.mkdir()
    geometry=args.quest_root/'geometries/xyz/HSiF.xyz'
    reference=args.quest_root/'data/json/MAIN/HSiF.json'
    shutil.copy2(geometry,folder/'geometry.xyz');shutil.copy2(reference,folder/'quest_reference.json')
    lines=geometry.read_text().splitlines();rr=[r.split() for r in lines[2:2+int(lines[0])]]
    state=GFN2Calculator(tuple(r[0] for r in rr),temperature_kelvin=0.).evaluate(
        np.array([[float(x) for x in r[1:4]] for r in rr]),retain_orbitals=True,compute_bond_orders=False,compute_cm5=False).orbital_state
    raw=grimme_xtb_stda(state,roots=100000,spectral_range_ev=12.)
    functions=_cartesian_basis_functions(state);overlap,_,_=atomic_multipole_integrals(functions)
    descriptions,_=describe(state,raw,np.zeros((np.count_nonzero(raw.excitation_energies_hartree>0),6)),functions,overlap,'sy')
    candidates=[r for r in descriptions if r['character']=='npi']
    if not candidates:raise RuntimeError('predeclared HSiF sigma-pi target unresolved')
    match=candidates[0];index=match['root']-1;ref=json.loads(reference.read_text())[0]
    if ref['Type']!='spi' or ref['Spin']!=1 or ref['Safe ? (~50 meV)']!='Y':
        raise RuntimeError('predeclared HSiF reference changed')
    result=correct_tda_three_channel_vertical_energies(state,raw,parameters=params,non_pi_n_weights=0.,state_indices=(index,))
    auto=correct_pi_star_three_channel_vertical_energies(state,raw,parameters=params,non_pi_n_weights=0.,state_indices=(index,))
    value=float(result.corrected_excitation_energies_hartree[0]*EV)
    doc['rows'].append(dict(system='HSiF',family='spi',root=index+1,quest_state=ref['State'],reference_ev=ref['TBE/AVTZ'],
        raw_ev=match['energy_ev'],corrected_ev=value,error_ev=value-ref['TBE/AVTZ'],
        pi_pi_weight=float(result.channel_weights[0,2]),channel_weights_n_sigma_pi=result.channel_weights[0].tolist(),
        automatic_eligible=auto.correction is not None,automatic_corrected_ev=value if auto.correction is not None else None,
        sigma_training_molecule=False,acceptor_weight=float(auto.diagnostics.state_acceptor_weights[0]),
        two_channel_corrected_ev=match['energy_ev']+float(result.channel_weights[0,1])*N_DELTA+float(result.channel_weights[0,2])*PI_DELTA))
    np.savez_compressed(folder/'resident_eigenpairs.npz',energies=raw.excitation_energies_hartree,
                        amplitudes=raw.amplitudes,occupied=raw.occupied_orbitals,virtual=raw.virtual_orbitals)
    for name in calibration_molecules:
        training=[r for r in sigma_rows if r['system']!=name]
        held=[r for r in sigma_rows if r['system']==name]
        fitted=fit_sigma(training)
        for r in held:
            predicted=r['raw_ev']+(1-r['pi_pi_weight'])*fitted+r['pi_pi_weight']*PI_DELTA
            doc['sigma_cross_validation'].append(dict(system=name,root=r['root'],reference_ev=r['reference_ev'],
                sigma_delta_ev=fitted,corrected_ev=predicted,error_ev=predicted-r['reference_ev'],
                training_molecules=sorted({x['system'] for x in training})))
    independent=[r for r in doc['rows'] if not r['sigma_training_molecule']]
    doc['metrics']={key:metrics(doc['rows'],key) for key in ('raw_ev','corrected_ev','automatic_corrected_ev')}
    doc['independent_molecules']=sorted({r['system'] for r in independent})
    doc['strict_independent_metrics']={key:metrics(independent,key) for key in ('raw_ev','corrected_ev','automatic_corrected_ev')}
    doc['independent_sigma_metrics']=metrics([r for r in independent if r['family']=='spi'],'corrected_ev')
    doc['sigma_cross_validation_metrics']=metrics(doc['sigma_cross_validation'],'corrected_ev')
    doc['families']={family:metrics([r for r in doc['rows'] if r['family']==family],'corrected_ev') for family in ('npi','spi','ppi')}
    doc['note']='Sigma endpoint estimated on six states from four molecules: these molecules are excluded from strict independent metrics. Sigma evidence uses leave-one-molecule-out cross-validation; six states are not six independent molecules. Source annotations use no energy fitting.'
    (args.output/'three_channel.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(json.dumps({k:doc[k] for k in ('parameters','metrics','strict_independent_metrics','families','sigma_cross_validation_metrics')},indent=2))


if __name__=='__main__':main()
