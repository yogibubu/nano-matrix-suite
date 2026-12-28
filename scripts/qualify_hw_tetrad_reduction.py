"""Qualify the diagonal A/Ir contact and the target block reconstruction."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.linalg import lstsq
from reduce_hw_tetrad_to_fit import sym,vec
from matrix_rovib.native_rotor import angular_momentum_operators,centrifugal_distortion_operators
from matrix_pdvci.effective import retained_unitary_property_orders
from full_metric_benchmark_common import require_compute_host


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);a=p.parse_args();require_compute_host();root=a.directory
 report=json.loads((root/'fit_convention_comparison.json').read_text());js=(1,2,3);angs={j:np.asarray(angular_momentum_operators(j)) for j in js}
 Aops={j:(np.eye(2*j+1),*(x@x for x in angs[j]),*centrifugal_distortion_operators(j,'A','Ir')[:5]) for j in js}
 genwords=((2,),(2,2,2),(0,0,2),(0,1,2),(1,1,2))
 audits=[]
 for chart in ('rectilinear','curvilinear'):
  raw=[np.load(root/(f'{chart}_reference_stage_J{j}.npz' if (root/f'{chart}_reference_stage_J{j}.npz').exists() else f'{chart}_common_contact_J{j}.npz'))['orders'] for j in js]
  target=[np.load(root/f'{chart}_normal_form_J{j}.npz') for j in js]
  Sdiag=[np.zeros_like(h[0]) for h in raw];parentrows=[]
  for parent in range(4):
   source=[];columns=[[] for _ in range(14)]
   for k,j in enumerate(js):
    nr=2*j+1;sl=slice(parent*nr,(parent+1)*nr);source.append(raw[k][2][sl,sl]);h0=raw[k][0][sl,sl]
    for i,op in enumerate(Aops[j]):columns[i].append(op)
    for i,w in enumerate(genwords):
     s=1j*sym(angs[j],w);columns[9+i].append(-(h0@s-s@h0))
   X=np.column_stack([vec(c) for c in columns]);scale=np.linalg.norm(X,axis=0);xx=X/scale
   beta,_,rank,sv=lstsq(xx,vec(source),cond=1e-12);beta/=scale
   residual=float(np.max(abs(X@beta-vec(source))))
   if rank!=14:raise ValueError(('diagonal A-reduction rank',chart,parent,rank))
   for k,j in enumerate(js):
    nr=2*j+1;sl=slice(parent*nr,(parent+1)*nr)
    Sdiag[k][sl,sl]=sum(c*1j*sym(angs[j],w) for c,w in zip(beta[9:],genwords))
   parentrows.append(dict(parent=['nu8','nu10','nu11','2nu9'][parent],rank=int(rank),condition_number=float(sv[0]/sv[-1]),A_reduction_matrix_residual_cm=residual,constant_and_rotational_coefficients_cm=beta[:9].tolist()))
  target_change=0.;herm=0.;[]
  for k,j in enumerate(js):
   nr=2*j+1;S=target[k]['second_generator']+Sdiag[k]
   U=(np.eye(4*nr),np.zeros_like(S),S)
   final=retained_unitary_property_orders(raw[k],U,U)
   sl=(slice(nr,2*nr),slice(3*nr,4*nr))
   target_change=max(target_change,float(np.max(abs(final[2][sl]-target[k]['orders'][2][sl]))))
   herm=max(herm,float(np.max(abs(final[2]-final[2].conj().T))))
   np.savez_compressed(root/f'{chart}_A_Ir_final_J{j}.npz',orders=np.array(final),second_generator=S)
  audits.append(dict(chart=chart,diagonal_A_reduction=parentrows,maximum_target_block_change_from_diagonal_A_contact_cm=target_change,hermiticity_error_cm=herm))
 report['diagonal_A_Ir_qualification']=audits
 report['between_chart_xi_difference_cm']=abs(report['rows'][0]['xi_b_cm']-report['rows'][1]['xi_b_cm'])
 report['between_chart_eta_difference_cm']=abs(report['rows'][0]['eta_bc_cm']-report['rows'][1]['eta_bc_cm'])
 report['comparison_convention']='same four-parent partition, R-coordinate canonical gauge, experimental absent first-order channels eliminated, quartic angular normal form with generator having no retained iJb or {Jb,Jc} component, diagonal Watson A/Ir reduction'
 report['insertion_order']=2
 report['interpretation']='parameter comparison through the stated angular degree; generated degree-five terms are archived, not included in the quartic normal form'
 (root/'fit_convention_comparison_qualified.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(rows=report['rows'],diagonal_A_Ir_qualification=audits),indent=2))

if __name__=='__main__':main()
