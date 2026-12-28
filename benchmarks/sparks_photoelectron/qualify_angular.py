"""Compare independent angular quadrature with the reference angular processor."""
import argparse,json
from pathlib import Path
import numpy as np
from matrix_sparks import photoelectron_angular_parameters
from matrix_sparks.continuum import RealSphericalChannels
from matrix_sparks.reference.tiresia.continuum_data import read_continuum
from matrix_sparks.execution import require_compute_host

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--reference',type=Path,required=True)
p.add_argument('--sigma-beta',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();host=require_compute_host()
r=read_continuum(a.reference)
labels=sorted(set((l,m) for s in r.symmetries for deg in s.angular_expansions for channel in deg for l,m,c in channel))
channels=RealSphericalChannels(labels)
lookup={v:i for i,v in enumerate(labels)}
rows=[]
reference=np.loadtxt(a.sigma_beta).reshape(len(r.frames),len(r.bound_energies),-1)
for frame,expected in zip(r.frames,reference,strict=True):
    dipole=np.zeros((len(r.bound_component_parents),3,len(labels)),complex)
    for symmetry,amp in zip(r.symmetries,frame.amplitudes,strict=True):
        for deg,expansion in enumerate(symmetry.angular_expansions):
            for c,terms in enumerate(expansion):
                for l,m,weight in terms:
                    dipole[:,:,lookup[l,m]]+=weight*amp[deg,:,c,:].T
    answer=photoelectron_angular_parameters(dipole,channels,
        electron_energy_hartree=frame.energy,residual_charge=r.residual_charge)
    for parent,target in enumerate(expected):
        mask=r.bound_component_parents==parent
        b=answer['summed_dipole_strength'][mask].sum()
        longitudinal=answer['longitudinal_angular_integral'][mask].sum()
        rows.append(dict(energy_hartree=frame.energy,initial_state=parent,
            beta=float(3*longitudinal/b-1),reference_beta=float(target[2])))
report=dict(host=host,energies=len(rows),maximum_beta_absolute_difference=max(abs(x['beta']-x['reference_beta']) for x in rows),
            rows=rows,reference_convention='same reference channel dipoles; independent angular quadrature versus reference Wigner contractions')
a.output.write_text(json.dumps(report,indent=2)+'\n');print(report['maximum_beta_absolute_difference'])
