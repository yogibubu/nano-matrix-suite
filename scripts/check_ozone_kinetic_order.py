"""Fixed complete PES: G/G'/G'' and constant scalar versus full native kinetics."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator,eigsh
from full_metric_benchmark_common import require_compute_host
from reference_ozone_full_ci import build_complete_ozone_operator
from benchmark_reduced_ozone import CM,AMU
from matrix_pdvci.reduced_internal import perturbative_stretch_mode
from matrix_pdvci.curvilinear import CurvilinearMetricExpansion,curvilinear_metric_terms
from matrix_trinity.polyspherical_kinetic import ModalProduct,apply_modal_products
from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator
host=require_compute_host();root=Path('docs/science/ozone_reduced_20261122/oracle');source=root.parent/'source';d=np.load(root/'reference_derivatives.npz')
import torch
torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
report=[]
for size,nq in [(10,26),(12,30)]:
 h,_,_,_,_=build_complete_ozone_operator(d,source,size,nq)
 modes=tuple(perturbative_stretch_mode(d['f2'][i,i],0,0,d['g0'][i,i]/AMU,label=str(i),retained=size) for i in range(3))
 terms=curvilinear_metric_terms(modes,CurvilinearMetricExpansion(*[d['g'+str(k)]*CM/AMU for k in range(3)]),residual_only=False)
 sop=[ModalProduct(t.coefficient,tuple((i,modes[i].operators[name]) for i,name in t.factors)) for t in terms]
 eq=d['equilibrium'];ell=np.r_[2/eq[:2],np.cos(eq[2])/np.sin(eq[2])];dell=np.diag(np.r_[-2/eq[:2]**2,-1/np.sin(eq[2])**2])
 scalar=CM/AMU*(.25*np.einsum('iji,j',d['g1'],ell)+.25*np.sum(d['g0']*dell)+.125*ell@d['g0']@ell)
 def action(x):return np.real_if_close(apply_modal_products(sop,x,(size,)*3))+scalar*x
 ref=LinearOperator(h.shape,matvec=action,matmat=action,rmatvec=action,dtype=float)
 op=NativeTensorQuadratureOperator(h.basis,h.functions,h.residual,reference=ref,maximum_workspace_bytes=2*1024**3)
 e,u=eigsh(op,k=4,which='SA',tol=1e-10,v0=np.random.default_rng(5612).normal(size=h.shape[0]));e=np.sort(e)
 full=np.load(root/f'full_ci_{size}_{nq}.npz')['energies_cm'][:4]
 row=dict(size=size,quadrature=nq,pes_unchanged=True,kinetic='G through second derivatives plus reference scalar',origins_cm=(e-e[0]).tolist(),full_origins_cm=(full-full[0]).tolist(),kinetic_change_cm=((e-e[0])-(full-full[0])).tolist())
 report.append(row);print(row,flush=True)
(root/'kinetic_order_control.json').write_text(json.dumps(report,indent=2)+'\n')
