"""Re-diagonalize cached native 3D surfaces with the committed LOCK operator.

No PES evaluation, coordinate regeneration, or electronic calculations.
"""
from datetime import datetime,timezone
import hashlib,inspect,json,os,traceback
import numpy as np
from fit_three_hydrogen_surface import ROOT,BASE,save
from matrix_rovib.lam_rotation import read_lam_rotation_surface,solve_lam_rotation,write_lam_rotation_result,LAM_KINETIC_CONVENTION
import matrix_rovib.lam_rotation as kinetic
OUT=BASE/os.environ['FAM_REPLAY_OUT'];SOURCE=BASE/os.environ['FAM_REPLAY_SOURCE'];ROT=505379.0090099937;CM_MHZ=29979.2458

def state(stage,**kw):
 r=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),host=os.uname().nodename,kinetic_convention=LAM_KINETIC_CONVENTION);r.update(kw);save(OUT/'status.json',r);print(json.dumps(r),flush=True)
def main():
 if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerics only')
 if LAM_KINETIC_CONVENTION!='matrix.lock.primitive_kinetic_flux.v3':raise RuntimeError('Corrected canonical LOCK runtime was not selected')
 fragment=(ROOT/'kinetic_boundary_c3cf34f2.txt').read_text();actual=inspect.getsource(kinetic._apply_confined_metric_kinetic)
 if hashlib.sha256(actual.encode()).hexdigest()!=hashlib.sha256(fragment.encode()).hexdigest():raise RuntimeError('Canonical kinetic function digest mismatch')
 cfg=np.load(BASE/'chart_3D.npz');ref=cfg['reference_A'];m=cfg['masses_amu'];x0=ref-np.average(ref,axis=0,weights=m);I0=sum(mm*(r@r*np.eye(3)-np.outer(r,r)) for mm,r in zip(m,x0));Be=ROT/np.linalg.eigvalsh(I0);rows=[]
 for size in map(int,os.environ['FAM_REPLAY_GRIDS'].split(',')):
  path=SOURCE/f'grid{size}_surface.npz';surface=read_lam_rotation_surface(path);sourcehash=hashlib.sha256(path.read_bytes()).hexdigest();q=np.stack(np.meshgrid(*surface.coordinates,indexing='ij'),axis=-1).reshape(-1,3)
  for retained in map(int,os.environ.get('FAM_REPLAY_STATES','80,120').split(',')):
   state('diagonalizing',grid=size,retained_states=retained,isotopologue='parent',source_surface=str(path),source_sha256=sourcehash)
   result=solve_lam_rotation(surface,j_values=(0,1),lam_state_count=retained,level_count=8,diagonalizer_backend='arpack',primitive_basis='dvr',workers=1);output=write_lam_rotation_result(OUT/f'grid{size}_states{retained}_levels.json',result,surface_path=path);levels=json.loads(output.read_text());j1=np.sort([r['energy_MHz'] for r in levels['blocks']['1']])[:3]-levels['ground_energy_MHz'];lo,mid,hi=j1;ABC=np.array([mid+hi-lo,lo+hi-mid,lo+mid-hi])/2;vec=result.basis.vectors;prob=abs(vec[:,0])**2;prob/=prob.sum();wall=[max(abs(g))+float(g[1]-g[0]) for g in surface.coordinates];edge=[float(prob[abs(q[:,i])>.85*wall[i]].sum()) for i in range(3)];gaps=(np.array(levels['lam_basis_energies_MHz'])-levels['lam_basis_energies_MHz'][0])/CM_MHZ
   mu=np.asarray(surface.dipole_au).reshape(-1,3);moments=vec.conj().T@(mu*vec[:,0,None]);strength=np.sum(abs(moments)**2,axis=1)
   row=dict(IR_transition_gaps_cm=gaps[1:].tolist(),IR_transition_strength_au2=strength[1:].tolist(),grid=size,retained_states=retained,isotopologue='parent',effective_ABC_MHz=ABC.tolist(),DVR_minus_planar_Be_MHz=(ABC-Be).tolist(),J0_gaps_cm=gaps[:12].tolist(),ground_outer_15percent_probability_per_axis=edge,physical_walls_q=wall,kinetic_convention=LAM_KINETIC_CONVENTION,core_commit='c3cf34f2',source_surface_sha256=sourcehash,new_QM_jobs=0,scope='Frozen nine-mode bath diagnostic; not a final hybrid DeltaVib');rows.append(row);save(OUT/'results.json',rows);state('variant_complete',**row)
 state('diagnostic_complete',final_DeltaVib_ready=False,new_QM_jobs=0)
if __name__=='__main__':
 try:main()
 except Exception as e:state('failed',error=str(e),traceback=traceback.format_exc());raise
