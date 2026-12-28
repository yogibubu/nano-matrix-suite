"""Audit completed GDV S1 data without electronic or spectral recomputation."""
import argparse,json,re,socket,hashlib,numpy as np
from pathlib import Path
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data
from matrix_trinity.vibronic_workflow import vibronic_json_value
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
request=json.loads((a.directory/'request.json').read_text());f=a.directory/Path(request.get('checkpoint','4pyrone_S1_B3LYP_631plusGd.chk')).with_suffix('.fchk');log=a.directory/Path(request.get('input_file','4pyrone_S1_B3LYP_opt_freq.gjf')).with_suffix('.log')
data=read_gaussian_vibronic_data(f);raw=read_gaussian_fchk(f);text=log.read_text()
e=data['electronic']
xyz=data['coordinates_bohr']*.529177210903;heavy=xyz[data['atomic_numbers']>1];center=heavy.mean(axis=0);normal=np.linalg.svd(heavy-center)[2][-1];dist=(heavy-center)@normal
result=dict(heavy_atom_plane_rms_angstrom=float(np.sqrt(np.mean(dist**2))),heavy_atom_plane_max_angstrom=float(np.max(abs(dist))),host=socket.getfqdn(),method='TD-B3LYP/6-31+G(d)',route=request.get('approved_route','#p B3LYP/6-31+G(d) TD=(Singlets,Root=1) Opt Freq'),normal_termination='Normal termination of Gaussian' in text,optimization_completed='Optimization completed.' in text,frequencies_cm=raw.harmonic_frequencies_cm,negative_frequency_count=int(sum(raw.harmonic_frequencies_cm<0)),energy_hartree=data['energy_hartree'],point_groups=re.findall(r'Full point group\s+(\S+)',text),electronic=e,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [f,log]},new_spectrum_claimed=False)
modes=raw.normal_modes.reshape(-1,len(raw.atomic_numbers),3);result['imaginary_modes']=[dict(mode_1based=i+1,frequency_cm=float(w),out_of_plane_cartesian_norm_fraction=float(np.sum((modes[i]@normal)**2)/np.sum(modes[i]**2))) for i,w in enumerate(raw.harmonic_frequencies_cm) if w<0]
(a.directory/'analysis.json').write_text(json.dumps(vibronic_json_value(result),indent=2)+'\n')
print(json.dumps(vibronic_json_value(result),indent=2))
