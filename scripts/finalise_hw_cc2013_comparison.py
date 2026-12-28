"""Summarize the two CC harmonic sets with the same revDSD physical vertices."""
from pathlib import Path
import argparse,concurrent.futures,json,subprocess,sys
import numpy as np
from scipy.linalg import eigh
from normalise_polyad_hw import array
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);a=p.parse_args();host=require_compute_host();base=a.base
 roots={'QZ':base/'hybrid_SE_CC_20261121','AVQZCV':base/'hybrid_SE_CC2013_20261121'};new=roots['AVQZCV'];out=new/'publication';out.mkdir(exist_ok=True)
 plan=json.loads((new/'perturbative_normal_20261121_axial/retained_plan.json').read_text());upper=json.dumps(plan['upper']);pair=np.zeros((2,12),int);pair[0,4]=1;pair[1,0]=2
 def bare(chart):
  target=new/f'{chart}_H31.json'
  subprocess.run([sys.executable,str(Path(__file__).with_name('calculate_normal_polyad_hw.py')),'--operators',str(new/'perturbative_normal_20261121_axial'/f'operators_{chart}.npz'),'--upper',upper,'--h31-only','--h31-pair',json.dumps(pair.tolist()),'--output',str(target)],check=True,stdout=subprocess.DEVNULL)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(bare,('rectilinear','curvilinear')))
 report=dict(host=host,comparison='2013 AVQZ+CV versus preceding QZ harmonics; identical physical SE/revDSD anharmonic and dipole derivatives',new_electronic_jobs=0,stretchings='perturbative',models={})
 for name,root in roots.items():
  models={c:json.loads((root/'perturbative_overtone_closure_20261121'/f'{c}_HW_closed.json').read_text()) for c in ('rectilinear','curvilinear')}
  series=json.loads((root/'rotational_extension_20261121/rotational_gap_summary.json').read_text());fit=json.loads((root/'experimental_tetrad_contact_20261121/fit_convention_comparison_qualified.json').read_text());ab=json.loads((root/'retained_h31_ablation_20261121/ablation_summary.json').read_text())
  selected=[r for r in series['rows'] if r['chart']=='curvilinear' and r['gap_shift_cm']==0]
  origin=models['curvilinear']['rotationless_origins_cm'];report['models'][name]=dict(origins_cm=origin,gap_cm=origin[3]-origin[2],J_series=selected,fit_convention=fit,ablation=ab,
    bare_H31={c:json.loads((root/f'{c}_H31.json').read_text())['H31'] for c in models},
    qualification=json.loads((root/'rotational_extension_20261121/qualification.json').read_text()))
 v=json.loads((new/'perturbative_overtone_closure_20261121/curvilinear_vector_closed.json').read_text());hv=sum(map(array,v['upper_hamiltonian_orders_cm']))[::3,::3];ez,uz=eigh(hv);parent=np.argmax(abs(uz)**2,axis=0);index=int(np.flatnonzero(parent==0)[0]);ground=float(np.linalg.eigvalsh(sum(map(array,v['lower_hamiltonian_orders_cm'])))[0]);freq=float(ez[index]-ground);d=uz.conj().T@sum(map(array,v['retained_moment_orders_debye'])).reshape(4,3)
 intensity=float(IR_TRANSITION_FACTOR*freq*np.sum(abs(d[index]/2.541746473)**2))
 check=dict(band='nu9',computed_rotationless_intensity_km_mol=intensity,frequency_cm=freq,experimental_integrated_km_mol=4.30,experimental_region_cm=[420,580],experimental_statistical_sigma_km_mol=.07,experimental_total_relative_uncertainty_better_than=.06,source='Tasinato thesis Table 8.4 / Stoppa et al. 2009',conversion_owner='matrix_trinity.gvpt2_spectroscopy.IR_TRANSITION_FACTOR',au_to_debye=2.541746473,relative_difference=intensity/4.30-1,scope='fundamental-region dipole scale, not overtone line validation')
 (new/'nu9_intensity_scale_check.json').write_text(json.dumps(check,indent=2)+'\n');report['models']['AVQZCV']['nu9_intensity_check']=check
 report['experimental']=dict(nu8_cm=928.117419,nu10_cm=929.486603,two_nu9_cm=968.7055,gap_cm=39.218897)
 (out/'harmonic_level_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(models={k:dict(gap=v['gap_cm'],J1=[(r['rotor_level'],r['HW_factor'],r['strength_D2']) for r in v['J_series'] if r['upper_J']==1],fit=[(r['xi_b_cm'],r['eta_bc_cm']) for r in v['fit_convention']['rows']]) for k,v in report['models'].items()},nu9=check),indent=2))

if __name__=='__main__':main()
