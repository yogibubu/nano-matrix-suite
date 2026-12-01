"""Export the archived molecular polynomial to Molpro's XSURF interface.

Only the ASCII layout comes from an HF/STO-3G probe. Every numerical geometry,
mode, force constant and property in the exported surface comes from the common
B3LYP H2CO archive. XSURF tables contain full increments V(q)-V(0), not already
subtracted n-mode coupling surfaces. The benchmark fixes VAM=0 on both sides.
"""
import bootstrap  # noqa: F401
from pathlib import Path
import re
import numpy as np
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_chem import BOHR_TO_ANGSTROM
from compare_h2co import polynomial
from h2co_symmetry import symmetry

HERE = Path(__file__).resolve().parent


def projected_terms(tensor, characters, property_character=None):
    target = np.ones(characters.shape[1], dtype=int) if property_character is None else property_character
    return [t for t in polynomial(tensor) if np.all(
        np.prod([characters[i]**int(k[1:]) for i, k in t.factors], axis=0) == target)]


def surfaces():
    data = np.load(HERE/'h2co_common_field.npz')
    sym, irreps, _ = symmetry(data, 8)
    chars = np.array([t[1] for t in sym.modal_characters])
    energy = projected_terms(data['f3_cm'], chars)+projected_terms(data['f4_cm'], chars)
    dipoles = [sum((projected_terms(data[name][a], chars, sym.property_characters[a])
                   for name in ('dipole_first', 'dipole_second', 'dipole_third')), []) for a in range(3)]
    return data, irreps, energy, dipoles


def evaluate(terms, q):
    return sum(t.coefficient*np.prod([q[i]**int(k[1:]) for i, k in t.factors]) for t in terms)


def export():
    data, irreps, energy, dipoles = surfaces()
    w = data['frequencies_cm']
    cart = data['modal_cartesian']
    mw = cart*np.sqrt(w/CM_PER_HARTREE)
    weighted=mw*np.sqrt(np.repeat(data['masses_amu'],3))[:,None]
    weighted/=np.linalg.norm(weighted,axis=0)
    hessian=weighted@np.diag((w/HESSIAN_EIGENVALUE_TO_CM)**2)@weighted.T
    template=(HERE/'molpro_surface_template.pot').read_text()
    header=template.split('### 1D SURFACES')[0]
    header = re.sub(r'### INPUT.*?### PROGRAM PARAMETERS',
                    '### INPUT\nArchived H2CO B3LYP quartic PES and cubic dipole, VAM=0 control\n\n### PROGRAM PARAMETERS', header, flags=re.S)
    header = header.replace('format_qff.pot_NEW', 'h2co_shared.pot')
    def replace_section(name, text):
        nonlocal header
        header = re.sub(r'### '+name+r'\n.*?(?=###)', '### '+name+'\n'+text+'\n\n', header, flags=re.S)
    atoms = ('O', 'C', 'H', 'H')
    replace_section('GEOMETRY', '\n'.join(f'{a:>4}'+ ''.join(f'{x:22.12f}' for x in row) for a,row in zip(atoms,data['xyz_bohr'])))
    replace_section('MASSES', '\n'.join(f'{a:>4}{m:22.10f}' for a,m in zip(atoms,data['masses_amu'])))
    displacement = '  Harm. freq.:    '+''.join(f'{x:16.9f}' for x in w)+'\n'
    displacement += '  Irred. rep.:    '+''.join(f'      {x:<3}  ({x:<3})' for x in irreps)+'\n'
    displacement += '\n'.join(('  Coordinates:    ' if i==0 else '                  ')+
                               ''.join(f'{x:16.13f}' for x in row) for i,row in enumerate(mw))
    replace_section('DISPLACEMENT VECTORS', displacement)
    replace_section('HESSIAN', '\n'.join(' '+''.join(f'{x:23.16f}' for x in row) for row in hessian))
    # The final header section has no following ### marker yet.
    header = header.split('### REFERENCE')[0]+'### REFERENCE\n                              Energy          Dipole X          Dipole Y          Dipole Z\n'+'  LABEL1          '+''.join(f'{0.:18.12f}' for _ in range(4))+'\n\n'
    lines = [header]
    modes=()
    for line in ('### 1D SURFACES'+template.split('### 1D SURFACES',1)[1]).splitlines():
        if 'SURFACE: MODES:' in line:
            modes=tuple(int(x)-1 for x in line.split('MODES:')[1].split('(')[0].split())
        parts=line.split()
        try:
            values=[float(x) for x in parts]
        except ValueError:
            values=[]
        if modes and len(values)==len(modes)+4:
            q=np.zeros(6)
            q[list(modes)]=np.array(values[:len(modes)])*np.sqrt(w[list(modes)]/CM_PER_HARTREE)
            e=(.5*np.dot(w,q*q)+evaluate(energy,q))/CM_PER_HARTREE
            mu=[evaluate(terms,q) for terms in dipoles]
            line='  '+''.join(f'{float(x):16.10f}' for x in values[:len(modes)])+''.join(f'{float(x):18.12f}' for x in [e]+mu)
        lines.append(line)
    (HERE/'h2co_shared.pot').write_text('\n'.join(lines)+'\n')
    geometry='\n'.join(a+' '+ ' '.join(f'{x:.15f}' for x in row*BOHR_TO_ANGSTROM) for a,row in zip(atoms,data['xyz_bohr']))
    inp=f'''***,Common archived H2CO polynomial; no electronic surface acquisition
memory,128,m
orient,mass
geometry={{
4
H2CO
{geometry}
}}
mass,iso
basis=sto-3g
hf
frequencies,sym=auto
label1
{{xsurf,ndim=3,orient=old,skip=0
 vtaylor,type=qff
 disk,where=home,extern='h2co_shared.pot'}}
poly,vam=0,show=1
vscf,pot=poly,basis=ho,maxiter=0,vam=0,nbas=16
vci,pot=poly,version=2,multivci=0,reference=0,cimax=8,citype=6,levex=8,vam=0,thrup=1d-14,thrcf=1d-14,info=1
'''
    (HERE/'molpro_h2co_shared.inp').write_text(inp)
    (HERE/'molpro_h2co_selected.inp').write_text(inp.replace('version=2','version=1'))


if __name__=='__main__':
    export()
