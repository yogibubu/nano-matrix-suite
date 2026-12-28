"""Verify nearby chemical modes in the original OH + methanol J sectors.

The sectors are taken from the submitted molecular request. Their energies,
counts, channel probabilities and collision parameters remain unchanged.
"""
from pathlib import Path
import argparse
import subprocess
import socket
import platform
import sys
import gzip
import json
import hashlib

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
if socket.getfqdn().lower() != 'oracle.sns.it':
    if platform.system() != 'Darwin' or subprocess.check_output(
        ['scutil', '--get', 'ComputerName'], text=True).strip() != 'Mac Studio di Vincenzo':
        raise SystemExit('Verified MAC-STUDIO or Oracle required')
r = args.root.resolve()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(p) for p in (r / 'packages').glob('*/src')]
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import block_diag,diags
from threadpoolctl import threadpool_limits
from matrix_kinetics.master_equation import StateMeasure,MasterEquationBuilder,BathCoupledEquation,ExponentialDownOperator,low_eigenvalue_reduction
from matrix_kinetics.master_equation.states import rates_from_crp,association_from_shared_crp
from matrix_kinetics.master_equation.collisions import bath_collision_frequency
path=r.parent/'me-final-capture-20261120/request.json.gz';req=json.loads(gzip.decompress(path.read_bytes()));w=req['wells'][0];E=np.array(w['energy_cm']);width=np.array(w['width_cm']);logs=np.array(w['log_counts']);js=np.array(w['J'])
pairs=[{'J':[48.,35.]},{'J':[68.,46.]},{'J':[8.,34.]}];rows=[]
with threadpool_limits(limits=1):
 for pair in pairs:
  labels=pair['J'];target=out/('J'+'_'.join(format(j,'g')for j in labels)+'.json')
  if target.exists():rows.append(json.loads(target.read_text()));continue
  T=298.;nu=bath_collision_frequency(T,1e5,1.,well_mass_amu=49.0289544,bath_mass_amu=28.0134,collision_diameter_angstrom=4.5);alpha=200*(T/300)**.8
  blocks=[];kernels=[];channel_rates=[];references=[];sources=[];reference_vectors=[]
  for j in labels:
   ix=js==j;b=StateMeasure(f'RC_J{j:g}',E[ix],width[ix],logs[ix],req['energy_reference'],('SAM','LAM','rotation'),np.full(ix.sum(),j));blocks.append(b)
   rates={ch['name']:rates_from_crp(b,np.array(ch['crp'])[ix])for ch in req['product_channels']}
   ti=req['temperatures_K'].index(T);capture,incoming,reverse=association_from_shared_crp(b,np.array(req['capture']['crp'])[ix],T,reactant_log_partition_per_cm3=req['capture']['reactant_log_partition_per_cm3'][ti]);rates['return_to_reactants']=reverse;sources.append(incoming)
   kernel=ExponentialDownOperator(b,T,alpha,nu);dense=kernel.dense_matrix(maximum_states=b.size);kernels.append(dense);channel_rates.append(rates)
   local=dense-np.diag(sum(rates.values()));l=b.thermal_log_weights(T);root=np.exp((l-l.max())/2);S=local*root[None,:]/root[:,None];ev,V=eigh((S+S.T)/2,subset_by_index=(b.size-3,b.size-1));references.append(ev[::-1]);reference_vectors.append(root[:,None]*V[:,::-1])
  builder=MasterEquationBuilder(blocks,T)
  for b,rates in zip(blocks,channel_rates):
   for name,rate in rates.items():builder.add_sink(b.well,name,rate)
  chemical=builder.build()
  from matrix_kinetics.master_equation.network import ChemicalMasterEquation
  combined=ChemicalMasterEquation(tuple(blocks),chemical.generator+block_diag(kernels,format='csc'),chemical.sink_rates,T)
  equation=BathCoupledEquation(combined,[]);full=equation.chemical_modes();reference=np.sort(np.array(references)[:,0])[::-1]
  # The two original fixed-J sectors remain distinct physical populations.
  # No energy, barrier, transfer parameter, or molecular count is adjusted.
  expected=np.diag([values[0]for values in references]);matrix_error=None if full.rates_s1 is None else float(abs(full.rates_s1-expected).max())
  row=dict(system='OH + CH3OH encounter complex',T_K=T,pressure_Pa=1e5,J=labels,states=combined.size,
    actual_angular_sectors=True,artificial_wells=0,chemical_eigenvalues_s1=reference.tolist(),
    chemical_relative_gap=float(abs(reference[0]-reference[1])/max(abs(reference))),
    full_valid=bool(full.valid),full_reason=full.reason,full_relative_eigenvalue_error=float(max(abs(full.eigenvalues_s1[:2]/reference-1))),
    eigen_residual=float(full.eigen_residual),projection_condition=float(full.population_condition_number),separation=float(full.separation_ratio),
    full_rate_matrix_maximum_absolute_error_s1=matrix_error,sources=[])
  offset=np.r_[0,np.cumsum([b.size for b in blocks])]
  for sector in range(2):
   source=np.zeros(combined.size);source[offset[sector]:offset[sector+1]]=sources[sector]
   sol=combined.stationary(source)
   local=kernels[sector]-np.diag(sum(channel_rates[sector].values()));refpop=np.linalg.solve(-local,sources[sector]);refyield={name:float(rate@refpop)for name,rate in channel_rates[sector].items()}
   row['sources'].append(dict(J=labels[sector],channel_yields=sol.sink_flux,reference_channel_yields=refyield,
    maximum_relative_yield_error=max(abs(sol.sink_flux[name]/value-1)for name,value in refyield.items()),stationary_residual=float(sol.relative_residual)))
  row['passed']=bool(full.valid and row['full_relative_eigenvalue_error']<1e-7 and row['eigen_residual']<1e-7 and max(x['maximum_relative_yield_error']for x in row['sources'])<1e-7)
  target.write_text(json.dumps(row,indent=2,allow_nan=False));rows.append(row);print('REAL_MOLECULE',row,flush=True)
 result=dict(host='Mac Studio di Vincenzo',input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),selection='all 201 native J sectors screened at the original 298 K / 1 bar; three closest slow-mode pairs with a relaxation gap of at least ten; parameters unchanged',scope='actual fixed-J molecular sectors, not different molecular isomers or fabricated wells',rows=rows,passed=all(row['passed']for row in rows),new_electronic_jobs=0)
 (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
