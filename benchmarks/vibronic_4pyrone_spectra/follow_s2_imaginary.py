import json,hashlib,numpy as np,socket
from pathlib import Path
from matrix_gaussian.fchk import read_gaussian_fchk
if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
parent=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_B3LYP_20261027')
source=parent/'4pyrone_S2_B3LYP_631plusGd.fchk'
r=read_gaussian_fchk(source)
mode=int(np.argmin(r.harmonic_frequencies_cm))
if r.harmonic_frequencies_cm[mode]>=0:raise RuntimeError('no imaginary mode to follow')
direction=r.normal_modes.reshape(-1,len(r.atomic_numbers),3)[mode]
direction=direction/np.linalg.norm(direction,axis=1).max()*.05
xyz=r.cartesian_coordinates_bohr*.529177210903+direction
root=parent/'follow-imaginary-plus';root.mkdir(exist_ok=True)
route='#p B3LYP/6-31+G(d) TD=(Singlets,Root=2) Opt Freq'
lines=['%chk=4pyrone_S2_B3LYP_631plusGd.chk','%mem=128GB','%nprocshared=32',route,'','4-pyrone S2: follow unstable normal mode from preceding stationary point','','0 1']
lines += [str(z)+' '+' '.join(f'{v:.12f}' for v in row) for z,row in zip(r.atomic_numbers,xyz)]
(root/'4pyrone_S2_B3LYP_opt_freq.gjf').write_text('\n'.join(lines)+'\n\n')
request=json.loads((parent/'request.json').read_text());request.update(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),starting_geometry='S2 C2 saddle displaced along imaginary normal mode; no additional keyword',imaginary_mode_1based=mode+1,imaginary_frequency_cm=float(r.harmonic_frequencies_cm[mode]),maximum_atomic_displacement_angstrom=.05,displacement_angstrom=direction.tolist())
(root/'request.json').write_text(json.dumps(request,indent=2)+'\n')
print(json.dumps(dict(frequency_cm=float(r.harmonic_frequencies_cm[mode]),direction=direction.tolist()),indent=2))
