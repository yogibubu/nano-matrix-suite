from fit import (
    OUT,
    itertools,
    json,
    np,
)
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2
z=np.load(OUT/'comparison_fields.npz');n=24
limit=np.load(OUT/'qm_reference_limit.npz');modal=z['normal_modes'].T@limit['delta_cart_Eh_bohr2']@z['normal_modes'];odd=set(limit['symmetry_breaking_modes']);delta=np.zeros((n,)*4);count=np.zeros_like(delta)
for k in range(n):
 v=-2*modal/z['step_s'][k]**2 if k in odd else np.zeros_like(modal)
 for i in range(n):
  for j in range(n):
   for ix in set(itertools.permutations((i,j,k,k))):delta[ix]+=v[i,j];count[ix]+=1
np.divide(delta,count,out=delta,where=count>0)
results={}
for label,cubic,quartic in [('QM',z['qm_F3'],z['qm_F4']+delta),('ZAFF_cubic',z['zaff_F3'],z['qm_F4']+delta),('ZAFF_quartic',z['qm_F3'],z['zaff_F4'])]:
 f3=cubic.copy();f4=quartic.copy()
 for axis in range(3):sl=[slice(None)]*3;sl[axis]=0;f3[tuple(sl)]=0
 for axis in range(4):sl=[slice(None)]*4;sl[axis]=0;f4[tuple(sl)]=0
 r=solve_sonic_gvpt2(SonicVPT2Input(z['qm_F2'],f3,f4,np.eye(n),np.zeros_like(f3),z['metric_second'],0.,quartic_coverage='semidiagonal'),max_quanta=2,max_states=500,resonance_policy='fermi_auto',fermi_basis_policy='tars_auto',polyad_excluded_modes=(0,))
 results[label]=r.fundamentals_cm.tolist()
(OUT/'split_frequency_error.json').write_text(json.dumps(results,indent=2)+'\n')
for i in range(1,n):print(i+1,*[round(results[k][i]-results['QM'][i],3) for k in ['ZAFF_cubic','ZAFF_quartic']],flush=True)
