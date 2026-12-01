#!/usr/bin/env python3
"""Frozen-parameter, symmetry-assigned QUEST holdout for vertical corrections."""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil

from compare_tda_orbital_references import (
    ROOT, np, GFN2Calculator, grimme_xtb_stda, atomic_multipole_integrals,
    _cartesian_basis_functions, describe, sha, revision,
)
from matrix_gfn2 import (
    GFN2OrbitalBasis, GFN2OrbitalState, ClosedShellSTDAResult,
    TDAPiStarPolicy, TDAAngularCorrectionParameters, assess_tda_pi_star_acceptors,
    correct_tda_vertical_energies, correct_pi_star_vertical_energies,
)
from matrix_gfn2.sf_tda import HARTREE_TO_EV as EV

# Targets and reflection signatures are fixed before the qualification run.
# Index is the QUEST record index; roots are selected by character and symmetry,
# never by proximity to reference or corrected energies. No original molecule
# is reused. In-plane axes follow each supplied Cartesian geometry.
CASES = [
 ('formamide','Formamide','sy',0,[(0,'npi',{})]),
 ('glyoxal','Glyoxal','sz',0,[(0,'npi',{'inv':-1})]),
 ('methanimine','Methanimine','sy',0,[(0,'npi',{})]),
 ('nitrosomethane_1','Nitrosomethane','sy',0,[(0,'npi',{})]),
 ('pyridine','Pyridine','sx',0,[(0,'npi',{'sy':1}),(1,'ppi',{'sy':-1})]),
 ('pyrazine','Pyrazine','sx',0,[(0,'npi',{'sy':1,'sz':1}),(2,'ppi',{'sy':-1,'sz':1})]),
 ('pyrimidine','Pyrimidine','sx',0,[(0,'npi',{'sy':1}),(2,'ppi',{'sy':-1})]),
 ('furan','Furan','sx',0,[(1,'ppi',{'sy':-1})]),
 ('thiophene','Thiophene','sx',0,[(0,'ppi',{'sy':1})]),
 ('cyclopentadiene','Cyclopentadiene','sx',0,[(0,'ppi',{'sy':-1})]),
 ('carbonyl_fluoride','Carbonyl_fluoride','sx',0,[(0,'npi',{'sy':-1})]),
 ('formylfluoride','Formylfluoride','sy',0,[(0,'npi',{})]),
 ('thioformaldehyde_1','Thioformaldehyde','sx',0,[(0,'npi',{'sy':-1}),(2,'ppi',{'sy':1})]),
 ('thioacetone','Thioacetone','sx',0,[(0,'npi',{'sy':-1}),(2,'ppi',{'sy':1})]),
 ('thioacrolein','Thioacrolein','sy',0,[(0,'npi',{})]),
 ('cyclopropene','Cyclopropene','sx',0,[(0,'spi',{'sy':1}),(1,'ppi',{'sy':-1})]),
 ('borole','Borole','sx',0,[(0,'ppi',{'sy':-1}),(1,'spi',{'sy':-1}),(2,'spi',{'sy':1})]),
 ('diazirine','Diazirine','sy',0,[(0,'npi',{'sx':1}),(1,'spi',{'sx':-1})]),
 ('pyridinium','Pyridinium','sy',1,[(0,'ppi',{'sx':-1}),(2,'spi',{'sx':1}),(5,'spi',{'sx':-1})]),
]
PARAMETERS = TDAAngularCorrectionParameters(6.545663990650025,5.386182130919213)


def synthetic_acceptor_checks():
    # Bonding pi, antibonding pi and antibonding sigma acceptors, with an
    # explicit nonorthogonal two-centre metric. Only pi* must be qualified.
    metric=np.eye(6)
    for axis,value in enumerate((.2,.2,-.1)):
        metric[axis,axis+3]=metric[axis+3,axis]=value
    x,y,z=np.eye(3)
    coefficients=np.column_stack((np.r_[y,y]/np.sqrt(2.4),np.r_[x,x]/np.sqrt(2.4),
                                  np.r_[x,-x]/np.sqrt(1.6),np.r_[z,z]/np.sqrt(1.8)))
    energies=np.array([-.5,.1,.2,.3])
    basis=GFN2OrbitalBasis(np.repeat([0,1],3),np.tile([2,3,4],2),np.arange(7),np.ones(6),np.ones(6),np.eye(6))
    state=GFN2OrbitalState('SYNTHETIC-PI-STAR',np.array([6,6]),np.array([[0.,0.,0.],[0.,0.,2.5]]),
        metric,metric@(coefficients*energies)@coefficients.T@metric,coefficients,energies,
        np.array([1.,0.,0.,0.]),np.array([1.,0.,0.,0.]),np.repeat([0,1],3),('p',)*6,basis,-1.,2,0,1)
    raw=ClosedShellSTDAResult(np.array([.1,.2,.3]),np.eye(3),np.zeros(3,dtype=int),np.array([1,2,3]),
                              3,0,np.zeros(3),True,'synthetic',1,state.model_id,False)
    result=correct_pi_star_vertical_energies(state,raw,parameters=PARAMETERS)
    accepted=result.diagnostics.accepted_orbitals.tolist()
    if accepted != [False,True,False] or result.correction.state_indices.tolist()!=[1]:
        raise RuntimeError('bonding-pi/pi-star/sigma-star synthetic distinction failed')
    mixed=replace(raw,amplitudes=np.array([[np.sqrt(.1),np.sqrt(.9),0.],
                                         [np.sqrt(.4),np.sqrt(.6),0.],[0.,0.,1.]]))
    mixed_result=correct_pi_star_vertical_energies(state,mixed,parameters=PARAMETERS)
    if mixed_result.diagnostics.eligible_states.tolist()!=[True,False,False]:
        raise RuntimeError('mixed acceptor eligibility check failed')
    rejected=correct_pi_star_vertical_energies(state,raw,parameters=PARAMETERS,state_indices=(2,0))
    if rejected.correction is not None or rejected.diagnostics.state_indices.tolist()!=[2,0]:
        raise RuntimeError('empty eligibility or root-order check failed')
    if not all(not a.flags.writeable for a in (result.diagnostics.p_weights,result.diagnostics.accepted_orbitals,
                                               result.correction.corrected_excitation_energies_hartree)):
        raise RuntimeError('automatic result arrays must be read-only')
    return dict(bonding_pi_rejected=True,antibonding_pi_accepted=True,antibonding_sigma_rejected=True,
                mixed_acceptors_checked=True,no_eligible_returns_none=True,requested_root_order_preserved=True,
                result_arrays_readonly=True)


def metrics(rows, key):
    selected=[r for r in rows if r.get(key) is not None]
    if not selected:
        return {'count':0}
    errors=np.array([r[key]-r['reference_ev'] for r in selected])
    return dict(count=len(selected),mae_ev=float(np.mean(np.abs(errors))),
                rmse_ev=float(np.sqrt(np.mean(errors**2))),mean_error_ev=float(np.mean(errors)),
                maximum_absolute_error_ev=float(np.max(np.abs(errors))))


def measure_control(geometry, root, folder):
    lines=(root/'geometries/xyz'/f'{geometry}.xyz').read_text().splitlines()
    rows=[line.split() for line in lines[2:2+int(lines[0])]]
    atoms=tuple(r[0] for r in rows)
    coordinates=np.array([[float(x) for x in r[1:4]] for r in rows])
    ground=GFN2Calculator(atoms,temperature_kelvin=0.).evaluate(coordinates,retain_orbitals=True,compute_bond_orders=False,compute_cm5=False)
    state=ground.orbital_state
    if not ground.converged or state is None:
        raise RuntimeError(f'negative-control ground state failed: {geometry}')
    raw=grimme_xtb_stda(state,roots=100000,spectral_range_ev=12.)
    report=correct_pi_star_vertical_energies(state,raw,parameters=PARAMETERS)
    return dict(system=geometry,roots=len(raw.excitation_energies_hartree),
                accepted_roots=report.diagnostics.state_indices[report.diagnostics.eligible_states].tolist(),
                maximum_state_acceptor_weight=float(max(report.diagnostics.state_acceptor_weights)),
                accepted_virtual_orbitals=report.diagnostics.orbital_indices[report.diagnostics.accepted_orbitals].tolist())


def original_set_checks(calibration):
    base=ROOT/'docs/reports/tda_reference_comparison_20261021'
    records=[]
    for name in sorted({r['system'] for r in calibration['rows']}):
        rows=[r for r in calibration['rows'] if r['system']==name]
        lines=(base/name/'geometry.xyz').read_text().splitlines()
        atoms_and_positions=[line.split() for line in lines[2:2+int(lines[0])]]
        atoms=tuple(r[0] for r in atoms_and_positions)
        coordinates=np.array([[float(x) for x in r[1:4]] for r in atoms_and_positions])
        state=GFN2Calculator(atoms,temperature_kelvin=0.).evaluate(coordinates,retain_orbitals=True,
                    compute_bond_orders=False,compute_cm5=False).orbital_state
        raw=grimme_xtb_stda(state,roots=100000,spectral_range_ev=12.)
        ids=tuple(r['root']-1 for r in rows)
        auto=correct_pi_star_vertical_energies(state,raw,parameters=PARAMETERS,state_indices=ids)
        if auto.correction is None or not np.all(auto.diagnostics.eligible_states):
            raise RuntimeError(f'original pi-star target no longer qualified: {name}')
        expected=np.array([r['corrections']['same_atom']['energy_ev'] for r in rows])
        difference=float(np.max(np.abs(auto.correction.corrected_excitation_energies_hartree*EV-expected)))
        if difference>1e-10:
            raise RuntimeError('automatic gating changed the original angular energies')
        record=dict(system=name,roots=[i+1 for i in ids],acceptor_weights=auto.diagnostics.state_acceptor_weights.tolist(),
                    maximum_original_energy_difference_ev=difference)
        if name=='dmab_twisted':
            rotation,_=np.linalg.qr(np.array([[.3,-.8,.2],[.4,.1,-.7],[.6,.2,.3]]))
            moved=GFN2Calculator(atoms,temperature_kelvin=0.).evaluate(coordinates@rotation.T+[2.,-3.,4.],
                    retain_orbitals=True,compute_bond_orders=False,compute_cm5=False).orbital_state
            moved_raw=grimme_xtb_stda(moved,roots=100000,spectral_range_ev=12.)
            moved_auto=correct_pi_star_vertical_energies(moved,moved_raw,parameters=PARAMETERS,state_indices=ids)
            difference=float(np.max(np.abs(moved_auto.diagnostics.state_acceptor_weights-auto.diagnostics.state_acceptor_weights)))
            if difference>1e-7 or not np.array_equal(moved_auto.diagnostics.eligible_states,auto.diagnostics.eligible_states):
                raise RuntimeError('nonplanar automatic gating is frame-dependent')
            record['nonplanar_rotation_translation_max_weight_difference']=difference
        records.append(record)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quest-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    root=args.quest_root.resolve()
    calibration=json.loads((ROOT/'docs/reports/tda_angular_validation_20261021/validation.json').read_text())
    original={r['system'] for r in calibration['rows']}
    if original & {c[0] for c in CASES}:
        raise RuntimeError('holdout overlaps the original molecular set')
    document=dict(schema='matrix.tda.angular_holdout.v1',parameters=asdict(PARAMETERS),policy=asdict(TDAPiStarPolicy()),
                  quest_commit=revision(root),quest_license='CC-BY-SA-4.0',quest_source='https://github.com/pfloos/QUESTDB',
                  driver_sha256=sha(__file__),classifier_sha256=sha(ROOT/'packages/matrix-gfn2/src/matrix_gfn2/tda_pi_star.py'),
                  original_molecules=sorted(original),assignment='lowest root satisfying predeclared hole/particle reflection character and transition parities',
                  spectral_window_ev=12.,electronic_temperature_kelvin=0.,cases=[],rows=[],negative_controls=[],
                  synthetic_checks=synthetic_acceptor_checks())
    for geometry,data,plane,charge,targets in CASES:
        folder=args.output/geometry
        folder.mkdir()
        geom=root/'geometries/xyz'/f'{geometry}.xyz'
        reference=root/'data/json/MAIN'/f'{data}.json'
        shutil.copy2(geom,folder/'geometry.xyz')
        shutil.copy2(reference,folder/'quest_reference.json')
        lines=geom.read_text().splitlines(); records=[line.split() for line in lines[2:2+int(lines[0])]]
        atoms=tuple(r[0] for r in records); coordinates=np.array([[float(x) for x in r[1:4]] for r in records])
        ground=GFN2Calculator(atoms,charge=charge,temperature_kelvin=0.).evaluate(coordinates,retain_orbitals=True,compute_bond_orders=False,compute_cm5=False)
        if not ground.converged or ground.orbital_state is None:
            raise RuntimeError(f'ground state failed: {geometry}')
        state=ground.orbital_state
        raw=grimme_xtb_stda(state,roots=100000,spectral_range_ev=12.)
        functions=_cartesian_basis_functions(state); overlap,_,_=atomic_multipole_integrals(functions)
        table=np.zeros((np.count_nonzero(raw.excitation_energies_hartree>0),6))
        descriptions,_=describe(state,raw,table,functions,overlap,plane)
        references=json.loads(reference.read_text())
        diagnostic=assess_tda_pi_star_acceptors(state,raw)
        np.savez_compressed(folder/'resident_eigenpairs.npz',energies=raw.excitation_energies_hartree,
                            amplitudes=raw.amplitudes,occupied=raw.occupied_orbitals,virtual=raw.virtual_orbitals)
        case=dict(system=geometry,charge=charge,plane=plane,geometry_sha256=sha(geom),reference_sha256=sha(reference),
                  roots=len(raw.excitation_energies_hartree),accepted_virtual_orbitals=diagnostic.orbital_indices[diagnostic.accepted_orbitals].tolist(),
                  orbitals=[dict(index=int(i),p_weight=float(p),pi_fraction=float(f),antibonding_share=float(a),antibonding_strength=float(s),accepted=bool(ok))
                            for i,p,f,a,s,ok in zip(diagnostic.orbital_indices,diagnostic.p_weights,diagnostic.pi_fractions,
                                                 diagnostic.antibonding_shares,diagnostic.antibonding_strengths,diagnostic.accepted_orbitals)])
        for record_index,family,parities in targets:
            ref=references[record_index]
            if not (ref['Spin']==1 and ref['Type']==family and ref['V/R']=='V' and ref['Safe ? (~50 meV)']=='Y'):
                raise RuntimeError(f'predeclared QUEST target changed: {data}/{record_index}')
            character='npi' if family=='spi' else family
            matches=[r for r in descriptions if r['character']==character and all(r['transition_parities'].get(op,0)*sign>.9 for op,sign in parities.items())]
            row=dict(system=geometry,family=family,quest_state=ref['State'].strip(),reference_ev=ref['TBE/AVTZ'],
                     quest_record_index=record_index,required_parities=parities,assigned=bool(matches))
            if matches:
                match=matches[0]; index=match['root']-1
                corr=correct_tda_vertical_energies(state,raw,parameters=PARAMETERS,state_indices=(index,))
                row.update(root=index+1,raw_ev=match['energy_ev'],corrected_ev=float(corr.corrected_excitation_energies_hartree[0]*EV),
                           error_ev=float(corr.corrected_excitation_energies_hartree[0]*EV-ref['TBE/AVTZ']),pi_pi_weight=float(corr.pi_pi_weights[0]),
                           automatic_eligible=bool(diagnostic.eligible_states[index]),acceptor_weight=float(diagnostic.state_acceptor_weights[index]),
                           transition_parities=match['transition_parities'])
                row['automatic_corrected_ev']=row['corrected_ev'] if row['automatic_eligible'] else None
            document['rows'].append(row)
        document['cases'].append(case)
        # Verify complete SCF/TDA covariance on one carbonyl and one sigma-pi case.
        if geometry in ('formamide','cyclopropene'):
            rotation,_=np.linalg.qr(np.array([[.3,-.8,.2],[.4,.1,-.7],[.6,.2,.3]]))
            moved=GFN2Calculator(atoms,charge=charge,temperature_kelvin=0.).evaluate(coordinates@rotation.T+[2.,-3.,4.],retain_orbitals=True,compute_bond_orders=False,compute_cm5=False)
            other=grimme_xtb_stda(moved.orbital_state,roots=100000,spectral_range_ev=12.)
            moved_diagnostic=assess_tda_pi_star_acceptors(moved.orbital_state,other)
            maximum=float(np.max(np.abs(moved_diagnostic.state_acceptor_weights-diagnostic.state_acceptor_weights)))
            invariant=bool(np.array_equal(moved_diagnostic.accepted_orbitals,diagnostic.accepted_orbitals))
            if maximum>1e-7 or not invariant:
                raise RuntimeError(f'acceptor frame covariance failed: {geometry}')
            signed=replace(state,coefficients=state.coefficients*np.where(np.arange(state.nmo)%2,1.,-1.))
            phase=assess_tda_pi_star_acceptors(signed,raw)
            phase_error=float(np.max(np.abs(phase.antibonding_strengths-diagnostic.antibonding_strengths)))
            if phase_error>1e-12:
                raise RuntimeError('pi-star phase invariance failed')
            case['invariance']=dict(state_weight_max_error=maximum,accepted_orbitals_invariant=invariant,phase_strength_max_error=phase_error)
        (args.output/'holdout.json').write_text(json.dumps(document,indent=2)+'\n')
        print(geometry,[(r['family'],r.get('root'),round(r.get('error_ev',0),3),round(r.get('acceptor_weight',0),3)) for r in document['rows'] if r['system']==geometry],flush=True)
    for control in ('water','ammonia','hydrogen_sulfide'):
        document['negative_controls'].append(measure_control(control,root,args.output))
    document['original_set_checks']=original_set_checks(calibration)
    rows=[r for r in document['rows'] if r['assigned']]
    document['metrics']={key:metrics(rows,key) for key in ('raw_ev','corrected_ev','automatic_corrected_ev')}
    document['raw_metrics_on_automatic_subset']=metrics([r for r in rows if r['automatic_eligible']],'raw_ev')
    document['families']={family:{key:metrics([r for r in rows if r['family']==family],key) for key in ('raw_ev','corrected_ev','automatic_corrected_ev')} for family in ('npi','ppi','spi')}
    # Endpoint checks are descriptive on the holdout, not changes to the model.
    document['endpoint_check']={family:dict(count=sum(r['family']==family for r in rows),
        required_shift_mean_ev=float(np.mean([r['reference_ev']-r['raw_ev'] for r in rows if r['family']==family])),
        required_shift_std_ev=float(np.std([r['reference_ev']-r['raw_ev'] for r in rows if r['family']==family]))) for family in ('npi','ppi','spi')}
    (args.output/'holdout.json').write_text(json.dumps(document,indent=2)+'\n')
    print(json.dumps({k:document[k] for k in ('metrics','families','endpoint_check','negative_controls')},indent=2),flush=True)


if __name__=='__main__':
    main()
