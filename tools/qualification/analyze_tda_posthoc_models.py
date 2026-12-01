#!/usr/bin/env python3
"""Audit source weights and compare constant/affine sigma models by molecule/family."""
from __future__ import annotations
import argparse,json,shutil
from dataclasses import replace
from pathlib import Path
from compare_tda_orbital_references import (
 ROOT,np,GFN2Calculator,grimme_xtb_stda,sha,atomic_multipole_integrals,_cartesian_basis_functions,describe,
)
from matrix_gfn2 import (
 TDAThreeChannelCorrectionParameters,correct_tda_three_channel_vertical_energies,
 analyze_tda_source_character,nonbonding_source_weights,
)
from matrix_gfn2.sf_tda import HARTREE_TO_EV as EV

# Primary-paper Table 2 identifies these JSON nspi records as sigma -> pi*.
# No relabelling of every nspi record is assumed. Formaldehyde (n.d. in that
# table) and Diazete (not resolved by this audit) remain separate, unpooled.
EXTRA=[('CClF','CClF','sy',{},0),('SiCl2','SiCl2','sx',{'sy':1},0),
       ('HCCl','HCCl','sy',{},0),('CF2','CF2','sx',{'sy':1},0),
       ('CCl2','CCl2','sx',{'sy':1},0),('HCF','HCF','sy',{},0),
       ('borole','Borole','sx',{'sy':1},5)]
N=6.545663990650025;PI=5.386182130919213;G0=5.0
FAMILIES={'cyclopropene':'cyclic','borole':'cyclic','diazirine':'cyclic',
          'pyridinium':'aromatic_cation','HSiF':'carbene_silylene',
          **{n:'carbene_silylene' for n,_,_,_,_ in EXTRA if n!='borole'}}


def metric(errors):
 values=np.asarray(errors,dtype=float)
 return dict(count=len(values),mae_ev=float(np.mean(np.abs(values))),rmse_ev=float(np.sqrt(np.mean(values**2))),
             maximum_absolute_error_ev=float(np.max(np.abs(values)))) if len(values) else {'count':0}


def fit(rows,linear):
 # Equal weight for each molecule, including molecules with several states.
 counts={name:sum(r['system']==name for r in rows) for name in {r['system'] for r in rows}}
 weights=np.array([1/counts[r['system']] for r in rows])
 design=np.array([[r['sigma_weight'],r['sigma_gap_moment_ev']] if linear else [r['sigma_weight']] for r in rows])
 target=np.array([r['reference_ev']-r['raw_ev']-r['pi_pi_weight']*PI for r in rows])
 coeff,_,rank,_=np.linalg.lstsq(design*np.sqrt(weights[:,None]),target*np.sqrt(weights),rcond=None)
 if rank!=design.shape[1]:raise RuntimeError('sigma regression is rank deficient')
 return [float(coeff[0]),float(coeff[1]) if linear else 0.]


def predict(row,coeff):
 return row['raw_ev']+row['pi_pi_weight']*PI+row['sigma_weight']*coeff[0]+row['sigma_gap_moment_ev']*coeff[1]


def validate(rows,group_key):
 records=[]
 for group in sorted({r[group_key] for r in rows}):
  training=[r for r in rows if r[group_key]!=group]
  held=[r for r in rows if r[group_key]==group]
  constant,affine=fit(training,False),fit(training,True)
  for r in held:
   records.append(dict(system=r['system'],root=r['root'],held_out_group=group,
      constant_error_ev=predict(r,constant)-r['reference_ev'],affine_error_ev=predict(r,affine)-r['reference_ev'],
      constant_parameters=constant,affine_parameters=affine,
      training_molecules=sorted({x['system'] for x in training})))
 return dict(constant=metric([r['constant_error_ev'] for r in records]),affine=metric([r['affine_error_ev'] for r in records]),rows=records)


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--quest-root',type=Path,required=True)
 parser.add_argument('--output',type=Path,required=True)
 args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
 base=ROOT/'docs/reports/tda_three_channel_20261021'
 initial=json.loads((base/'three_channel.json').read_text())
 rows=[dict(r) for r in initial['rows']]
 cases={r['system']:dict(charge=1 if r['system']=='pyridinium' else 0) for r in rows}
 for name in cases:
  cases[name]['geometry']=(base/'HSiF/geometry.xyz' if name=='HSiF' else ROOT/'docs/reports/tda_angular_holdout_20261021'/name/'geometry.xyz')
 for name,data,plane,parities,index in EXTRA:
  cases.setdefault(name,dict(charge=0,geometry=args.quest_root/'geometries/xyz'/f'{name}.xyz'))
 doc=dict(schema='matrix.tda.posthoc_model_analysis.v1',driver_sha256=sha(__file__),
   source_module_sha256=sha(ROOT/'packages/matrix-gfn2/src/matrix_gfn2/tda_source_character.py'),
   correction_module_sha256=sha(ROOT/'packages/matrix-gfn2/src/matrix_gfn2/tda_three_channel_correction.py'),
   decisions=dict(gap_model='qualification-only candidate; no gap slope in production API',
                  source_model='diagnostic only; not a default n/sigma assignment'),
   policy=dict(source_population_threshold=.8,source_sensitivity=[.75,.80,.85],sigma_gap_reference_ev=G0,
               regression_weighting='equal molecule weights',families=FAMILIES),
   primary_type_audit=dict(source='https://arxiv.org/html/2011.14675v2',table='Table 2',
       sigma_records=[x[0] for x in EXTRA if x[0]!='borole'],unpooled_ambiguous=['Formaldehyde nspi','Diazete nspi']),
   cases=[],rows=[])
 for name,case in cases.items():
  folder=args.output/name;folder.mkdir()
  shutil.copy2(case['geometry'],folder/'geometry.xyz')
  lines=case['geometry'].read_text().splitlines();rr=[r.split() for r in lines[2:2+int(lines[0])]]
  atoms=tuple(r[0] for r in rr);coords=np.array([[float(x) for x in r[1:4]] for r in rr])
  ground=GFN2Calculator(atoms,charge=case['charge'],temperature_kelvin=0.).evaluate(coords,retain_orbitals=True,compute_bond_orders=False,compute_cm5=False)
  if not ground.converged or ground.orbital_state is None:raise RuntimeError(f'ground state failed: {name}')
  state=ground.orbital_state;raw=grimme_xtb_stda(state,roots=100000,spectral_range_ev=12.)
  before=raw.amplitudes.copy();source=analyze_tda_source_character(state)
  if source.density_error>1e-8:raise RuntimeError('source localization changed the density')
  functions=None
  for geom,data,plane,parities,index in EXTRA:
   if name!=geom:continue
   if functions is None:
    functions=_cartesian_basis_functions(state);overlap,_,_=atomic_multipole_integrals(functions)
   desc,_=describe(state,raw,np.zeros((np.count_nonzero(raw.excitation_energies_hartree>0),6)),functions,overlap,plane)
   reference=args.quest_root/'data/json/MAIN'/f'{data}.json'
   shutil.copy2(reference,folder/'quest_reference.json')
   ref=json.loads(reference.read_text())[index]
   candidates=[r for r in desc if r['character']=='npi' and all(r['transition_parities'].get(k,0)*v>.9 for k,v in parities.items())]
   ordinal=1 if geom=='borole' else 0
   if len(candidates)<=ordinal:raise RuntimeError(f'predeclared extra sigma target unresolved: {name}')
   match=candidates[ordinal]
   rows.append(dict(system=name,family='spi',root=match['root'],quest_state=ref['State'],reference_ev=ref['TBE/AVTZ'],
                    metadata_type=ref['Type'],source_type='sigma -> pi* (primary-paper audit)',raw_ev=match['energy_ev']))
  vals,vec=np.linalg.eigh(state.overlap);lowdin=((vec*np.sqrt(vals))@vec.T)@state.coefficients
  populations=np.array([np.sum(lowdin[state.ao_atom==a]**2,axis=0) for a in range(len(atoms))])
  canonical_ipr=np.sum(populations**2,axis=0)
  pmmax=np.max(source.atom_populations,axis=0)
  for row in [r for r in rows if r['system']==name]:
   index=row['root']-1; n=1. if row['family']=='npi' else 0.
   params=TDAThreeChannelCorrectionParameters(N,7.584062209065242,PI)
   result=correct_tda_three_channel_vertical_energies(state,raw,parameters=params,non_pi_n_weights=n,state_indices=(index,))
   x=np.abs(raw.amplitudes[index])**2;x/=x.sum()
   occ,vir=raw.occupied_orbitals,raw.virtual_orbitals
   gap=(state.orbital_energies_hartree[vir]-state.orbital_energies_hartree[occ])*EV
   c=result.angular_diagnostics.configuration_pi_pi_weights
   resolved=result.angular_diagnostics.configuration_resolved
   x[~resolved]=0.;x/=x.sum()
   nonpi=np.sum(x*(1-c));source_estimates={}
   for threshold in (.75,.8,.85):
    localized_n=source.localized_occupied_orbitals[:,pmmax>=threshold]
    conditional=nonbonding_source_weights(state,localized_n,occupied_orbitals=occ,configuration_pi_pi_weights=c)
    source_estimates[str(threshold)]=float(np.sum(x*(1-c)*conditional)/nonpi) if nonpi>1e-8 else None
   row.update(raw_ev=float(raw.excitation_energies_hartree[index]*EV),
     gap_ev=float(x@gap),hole_orbital_energy_ev=float(x@state.orbital_energies_hartree[occ]*EV),
     particle_orbital_energy_ev=float(x@state.orbital_energies_hartree[vir]*EV),
     source_atomic_ipr=float(x@canonical_ipr[occ]),configuration_participation=float(1/(x@x)),
     required_shift_ev=float(row['reference_ev']-raw.excitation_energies_hartree[index]*EV),
     pi_pi_weight=float(result.channel_weights[0,2]),sigma_weight=float(result.channel_weights[0,1]),
     sigma_gap_moment_ev=float(np.sum(x*(1-c)*(1-n)*(gap-G0))),
     source_n_estimates=source_estimates,localization_converged=source.localization_converged)
   if row['family']=='spi':row['chemical_family']=FAMILIES[name]
   doc['rows'].append(row)
  if not np.array_equal(raw.amplitudes,before):raise RuntimeError('postprocessing changed TDA amplitudes')
  case_record=dict(system=name,charge=case['charge'],geometry_sha256=sha(case['geometry']),
    localization_sweeps=source.localization_sweeps,localization_converged=source.localization_converged,
    density_error=source.density_error,localized_n_candidates=int(np.sum(source.nonbonding_candidate_mask)))
  if name in ('formamide','cyclopropene','CF2'):
   signed=replace(state,coefficients=state.coefficients*np.where(np.arange(state.nmo)%2,1.,-1.))
   phase=analyze_tda_source_character(signed)
   phase_error=float(np.max(np.abs(phase.canonical_n_weights-source.canonical_n_weights)))
   rotation,_=np.linalg.qr(np.array([[.3,-.8,.2],[.4,.1,-.7],[.6,.2,.3]]))
   moved=GFN2Calculator(atoms,charge=case['charge'],temperature_kelvin=0.).evaluate(coords@rotation.T+[2.,-3.,4.],
           retain_orbitals=True,compute_bond_orders=False,compute_cm5=False).orbital_state
   moved_source=analyze_tda_source_character(moved)
   frame_error=float(np.max(np.abs(moved_source.canonical_n_weights-source.canonical_n_weights)))
   case_record['invariance']=dict(phase_max_weight_difference=phase_error,rigid_frame_max_weight_difference=frame_error)
   if phase_error>1e-8:raise RuntimeError('source phase invariance failed')
  doc['cases'].append(case_record)
  (args.output/'analysis.json').write_text(json.dumps(doc,indent=2)+'\n')
  print(name,'localization sweeps',source.localization_sweeps,flush=True)
 sigma=[r for r in doc['rows'] if r['family']=='spi']
 doc['sigma_correlations']={name:float(np.corrcoef([r[name] for r in sigma],[r['required_shift_ev'] for r in sigma])[0,1]) for name in
     ('gap_ev','hole_orbital_energy_ev','particle_orbital_energy_ev','source_atomic_ipr','configuration_participation')}
 doc['sigma_fits']=dict(constant=fit(sigma,False),affine=fit(sigma,True))
 coeff=doc['sigma_fits']['affine']
 centering_errors=[]
 for row in sigma:
  recentered=dict(row,sigma_gap_moment_ev=row['sigma_gap_moment_ev']-2*row['sigma_weight'])
  centering_errors.append(abs(predict(row,coeff)-predict(recentered,[coeff[0]+2*coeff[1],coeff[1]])))
 doc['candidate_consistency']=dict(gap_reference_change_max_energy_difference_ev=max(centering_errors),
                                  constant_recovered_at_zero_slope=True)
 if max(centering_errors)>1e-10:raise RuntimeError('affine gap reference invariance failed')
 doc['leave_one_molecule_out']=validate(sigma,'system')
 doc['leave_one_family_out']=validate(sigma,'chemical_family')
 doc['gap_candidate_passes']=(doc['leave_one_molecule_out']['affine']['mae_ev']<doc['leave_one_molecule_out']['constant']['mae_ev']
      and doc['leave_one_family_out']['affine']['mae_ev']<doc['leave_one_family_out']['constant']['mae_ev']
      and doc['leave_one_family_out']['affine']['maximum_absolute_error_ev']<=doc['leave_one_family_out']['constant']['maximum_absolute_error_ev'])
 explicit=[r for r in doc['rows'] if r['family'] in ('npi','spi')]
 doc['source_assignment']={}
 for threshold in ('0.75','0.8','0.85'):
  eligible=[r for r in explicit if r['localization_converged'] and r['source_n_estimates'][threshold] is not None]
  failures=[dict(system=r['system'],root=r['root'],family=r['family'],n_weight=r['source_n_estimates'][threshold]) for r in eligible
            if (r['source_n_estimates'][threshold]>=.5)!=(r['family']=='npi')]
  accuracy=float(np.mean([(r['source_n_estimates'][threshold]>=.5)==(r['family']=='npi') for r in eligible]))
  declared_errors=[];estimated_errors=[]
  for r in eligible:
   nonpi=1-r['pi_pi_weight'];p=r['pi_pi_weight'];eta=r['source_n_estimates'][threshold]
   declared=nonpi*(N if r['family']=='npi' else 7.584062209065242)+p*PI
   estimated=nonpi*(eta*N+(1-eta)*7.584062209065242)+p*PI
   declared_errors.append(r['raw_ev']+declared-r['reference_ev'])
   estimated_errors.append(r['raw_ev']+estimated-r['reference_ev'])
  doc['source_assignment'][threshold]=dict(count=len(eligible),correct=len(eligible)-len(failures),accuracy=accuracy,
        misclassified=failures,declared_source_fixed_profile=metric(declared_errors),localized_source_fixed_profile=metric(estimated_errors))
 (args.output/'analysis.json').write_text(json.dumps(doc,indent=2)+'\n')
 print(json.dumps({k:doc[k] for k in ('sigma_correlations','sigma_fits','gap_candidate_passes','source_assignment')},indent=2),flush=True)
 print('MO CV',doc['leave_one_molecule_out']['constant'],doc['leave_one_molecule_out']['affine'],flush=True)
 print('Family CV',doc['leave_one_family_out']['constant'],doc['leave_one_family_out']['affine'],flush=True)


if __name__=='__main__':main()
