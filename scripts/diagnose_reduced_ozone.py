"""Frozen-Hamiltonian controls; no experimental fitting or source changes."""
from pathlib import Path
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from matrix_pdvci import ProductOperator,ProductTerm,product_states
from matrix_pdvci.reduced_internal import perturbative_stretch_mode,solve_reduced_pdvci
from matrix_pdvci.curvilinear import CurvilinearMetricExpansion,curvilinear_metric_terms
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2,_modalize_sonic_field
from benchmark_reduced_ozone import polynomial_terms,CM,AMU
host=require_compute_host();root=Path('docs/science/ozone_reduced_20261122/oracle');d=np.load(root/'reference_derivatives.npz')
f2,f3,f4=d['f2'],d['f3'],d['f4'];g0,g1,g2=d['g0'],d['g1'],d['g2']
full=SonicVPT2Input(f2,f3,f4,g0,g1,g2,0.);rf4=f4.copy()
for inds in np.ndindex(f4.shape):
 if len(set(inds))>2:rf4[inds]=0
pruned=solve_sonic_gvpt2(SonicVPT2Input(f2,f3,rf4,g0,g1,g2,0.),resonance_policy='gdv')
modes=tuple(perturbative_stretch_mode(f2[i,i],0,0,g0[i,i]/AMU,label=str(i),retained=10) for i in range(3))
terms=tuple(ProductTerm(1.,((i,'h1d_cm'),)) for i in range(3))
terms+=tuple(polynomial_terms([np.array(0),np.zeros(3),f2*CM],mixed_only=True))
terms+=curvilinear_metric_terms(modes,CurvilinearMetricExpansion(g0*CM/AMU,g1*0,g2*0))
op=ProductOperator(modes,terms);states=product_states(modes,use_virtual_space=True,maximum_total_quanta=6,energy_cutoff_cm=7000)
r=solve_reduced_pdvci(op,states,((0,0,0),(1,0,0),(0,1,0),(0,0,1)),maximum_selected=12)
report=dict(host=host,full_gvpt2=solve_sonic_gvpt2(full,resonance_policy='gdv').fundamentals_cm.tolist(),
 reduced_field_gvpt2=pruned.fundamentals_cm.tolist(),harmonic_gf_cm=_modalize_sonic_field(full)[0].tolist(),
 harmonic_reduced_cm=(r['energies_cm']-r['energies_cm'][0]).tolist(),selected=r['selected_count'])
(root/'diagnostic.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
