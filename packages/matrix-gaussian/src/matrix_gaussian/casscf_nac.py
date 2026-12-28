"""Read signed energy-weighted GDV SA-CASSCF derivative couplings.

L1003's printed ``Derivative Coupling`` vector is the energy-weighted
quantity in hartree/bohr, not the derivative coupling in inverse bohr.
The caller supplies the qualified native request and the ordered states.
"""
import hashlib
from pathlib import Path
import re
import numpy as np


def read_gdv_casscf_energy_weighted_nac(path, *, atom_count, native_iop10,
                                      selected_state):
    """Accept a completed full CI+orbital-response K=1, M=0, X=5 job.

    No phase, state assignment, geometry alignment or division by an energy
    gap is performed here. Those belong to the common-reference assembler.
    """
    if (isinstance(atom_count,bool)or not isinstance(atom_count,int)or atom_count<1
            or isinstance(native_iop10,bool)or not isinstance(native_iop10,int)
            or native_iop10//100000!=1 or native_iop10%1000!=5
            or native_iop10//10000%10!=0):
        raise ValueError('A positive atom count and full energy-weighted GDV response request are required')
    other=native_iop10//1000%10
    if (isinstance(selected_state,bool)or not isinstance(selected_state,int)
            or not 1<=other<selected_state):
        raise ValueError('An identified native other/selected state pair is required')
    path=Path(path);text=path.read_text()
    if ('Normal termination of Gaussian DV'not in text or 'Error termination'in text
            or 'CP-MCSCF equations will not be solved'in text):
        raise ValueError('The complete full-response native GDV job is required')
    if not re.search(rf'(?<!\d)10={native_iop10}(?=[,/])',text):
        raise ValueError('The native expanded route does not match the declared response request')
    headers=list(re.finditer(r'^\s*Derivative Coupling\s*$',text,re.MULTILINE))
    if len(headers)!=1:
        raise ValueError('One unambiguous native derivative-coupling table is required')
    rows=[]
    number=r'[-+]?(?:\d+\.\d*|\.\d+)(?:[DdEe][-+]?\d+)?'
    for line in text[headers[0].end():].splitlines():
        if not line.strip()and not rows:continue
        values=re.findall(number,line)
        if len(values)!=3:break
        rows.append([float(v.replace('D','E').replace('d','e'))for v in values])
        if len(rows)==atom_count:break
    vector=np.asarray(rows,float)
    if vector.shape!=(atom_count,3)or not np.isfinite(vector).all():
        raise ValueError('The complete finite atom-by-Cartesian coupling table is required')
    return dict(energy_weighted_cartesian_hartree_per_bohr=vector,
        native_other_state=other,native_selected_state=selected_state,
        units='hartree/bohr',energy_gap_division_applied=False,
        source_convention='GDV L1003 printed energy-weighted CI+orbital derivative coupling',
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
