#!/usr/bin/env python3
"""Insert matched MC vertical energies into the completed harmonic VG control."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from matrix_gf.harmonic import CM_PER_HARTREE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign',type=Path);p.add_argument('exports',type=Path)
    args=p.parse_args();r=args.campaign
    native=json.loads((r/'reference_qualification.json').read_text())
    if native['status']!='SPIN_AND_CI_SYMMETRY_VERIFIED':raise ValueError('Qualified MC root identities required')
    preparation=json.loads((r/'reference_matched/preparation.json').read_text())
    tuning=json.loads((r/'fields/tuning_qualification.json').read_text())
    if preparation['source_ground_fchk_sha256']!=tuning['S0_hessian_sha256']:
        raise ValueError('MC energies and VG fields must use the identical physical S0 geometry')
    out=r/'MC_VG_control';out.mkdir(exist_ok=True)
    if (out/'comparison.json').exists():raise RuntimeError('Preserve the completed MC VG control')
    roots=native['root_by_irrep'];states=native['states']
    e0=states[str(roots['A1'])]['MC_energy_hartree'];rows={}
    for label,filename in [('B1','npi_VG_full27.csv'),('B2','pipi_VG_full27.csv')]:
        energy=(states[str(roots[label])]['MC_energy_hartree']-e0)*27.211386245988
        shift=(energy-tuning['states'][label]['vertical_energy_ev'])*CM_PER_HARTREE/27.211386245988
        source=args.exports/filename;curve=np.loadtxt(source,delimiter=',',skiprows=1)
        shifted=curve.copy();shifted[:,0]+=shift
        area=np.trapezoid(curve[:,1],curve[:,0]);newarea=np.trapezoid(shifted[:,1],shifted[:,0])
        if not np.isclose(area,newarea,rtol=1e-12,atol=0):raise ValueError('The energy shift changed the optical strength')
        np.savetxt(out/filename,shifted,delimiter=',',header='wavenumber_cm,dipole_strength_au2_per_cm',comments='')
        rows[label]=dict(MC_vertical_energy_ev=energy,energy_shift_cm=shift,
            MC_VG_origin_ev=tuning['states'][label]['harmonic_VG_origin_ev']+shift/CM_PER_HARTREE*27.211386245988,
            integrated_dipole_strength_au2=float(newarea),H20_VG_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    report=dict(status='MC_ENERGY_VG_CONTROL_COMPLETE',states=rows,temperature_K=300,
        gaussian_sigma_cm=50,mode_count=27,FC_properties='unchanged H20',
        nuclear_field='unchanged H20 VG, retaining the S0 residual gradient',
        MC_reference_qualification_sha256=hashlib.sha256((r/'reference_qualification.json').read_bytes()).hexdigest(),
        A2_bare_FC_dipole_norm_au=tuning['A2_FC_dipole_norm_au'],
        A2_interstate_coupling_included=False,DVR_included=False)
    (out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
