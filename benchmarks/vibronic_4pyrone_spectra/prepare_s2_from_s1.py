import json,hashlib
from pathlib import Path
from matrix_gaussian.fchk import read_gaussian_fchk
root=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_B3LYP_20261027');root.mkdir(exist_ok=True)
source=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S1_B3LYP_20261027/4pyrone_S1_B3LYP_631plusGd.fchk')
r=read_gaussian_fchk(source)
route='#p B3LYP/6-31+G(d) TD=(Singlets,Root=2) Opt Freq'
lines=['%chk=4pyrone_S2_B3LYP_631plusGd.chk','%mem=128GB','%nprocshared=32',route,'','4-pyrone S2; starting converged nonplanar S1 geometry','','0 1']
lines += [str(z)+' '+' '.join(f'{v:.12f}' for v in xyz*.529177210903) for z,xyz in zip(r.atomic_numbers,r.cartesian_coordinates_bohr)]
(root/'4pyrone_S2_B3LYP_opt_freq.gjf').write_text('\n'.join(lines)+'\n\n')
request=dict(status='approved',authorization='User explicitly requests S2 optimization and frequencies with the established B3LYP protocol on 27 October 2026; only target root changes',input_file='4pyrone_S2_B3LYP_opt_freq.gjf',checkpoint='4pyrone_S2_B3LYP_631plusGd.chk',approved_route=route,source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),starting_geometry='converged nonplanar C2 S1',memory_gb=128,threads=32)
(root/'request.json').write_text(json.dumps(request,indent=2)+'\n')
