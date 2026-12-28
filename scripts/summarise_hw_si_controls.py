"""Read archived waves and switching results; no new molecular contraction."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from full_metric_benchmark_common import require_compute_host

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();host=require_compute_host();root=a.campaign
 rows=[];sources={};receipt=json.loads((root/'hybrid_receipt.json').read_text());labels=receipt['mode_labels'];nu11=np.zeros(12,int);nu11[labels.index(11)]=1
 for j in range(1,6):
  nr=2*j+1
  for chart in ['rectilinear','curvilinear']:
   file=root/'rotational_extension_20261121'/f'J{j}'/f'{chart}_physical.waves.npz';d=np.load(file)
   ix=np.flatnonzero(np.all(d['occupations']==nu11,axis=1));assert len(ix)==1
   w=d['upper_first'].reshape(len(d['occupations']),nr,4*nr)[ix[0]]
   # Only the saved first-order image on the nu11 parent is projected.
   rows.append(dict(J=j,chart=chart,nu11_from_nu8_wave_spectral_norm=float(np.linalg.norm(w[:,nr:2*nr],2)),nu11_from_full_working_wave_spectral_norm=float(np.linalg.norm(w,2))))
   sources[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
 bright=[]
 for variant in ['full','off','induced_only']:
  file=root/'retained_h31_ablation_20261121'/f'J1_{variant}_HW.json';d=json.loads(file.read_text());sources[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
  bright.extend(dict(r,variant=variant) for r in d['rows'] if r['band']==1 and r['rotor_level']==1 and r['lower_level']==0)
 report=dict(host=host,scope='projection of existing first-order waves onto nu11 and extraction of already saved bright-line ablation',new_electronic_jobs=0,new_molecular_contractions=0,nu11_rows=rows,nu11_harmonic_frequency_cm=receipt['harmonic_frequencies_cm'][labels.index(11)],nu8_harmonic_frequency_cm=receipt['harmonic_frequencies_cm'][labels.index(8)],bright_nu8_tau1_rows=bright,source_sha256=sources)
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(nu11_rows=rows,bright=[{k:r[k] for k in ['variant','strength_D2','HW_factor']} for r in bright]),indent=2))
if __name__=='__main__':main()
