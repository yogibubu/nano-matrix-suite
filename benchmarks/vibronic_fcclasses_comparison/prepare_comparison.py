"""Prepare matched FCclasses3 FC and FC+HT controls from saved harmonic models.

Run on verified Oracle. No electronic calculation or new nuclear model.
"""
import json
from pathlib import Path
import socket
import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.fcclasses_export import export_fcclasses_harmonic
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_fcclasses_20261029')
SOURCE=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_properties_20261027')


def water_model():
    source=Path('/home/enzo/sati_h2o_ionization_20261020')
    initial,final=[read_gaussian_fchk(source/(name+'.fchk')) for name in ('h2o','h2o_plus')]
    mass=initial.masses_amu
    ui,uf=[gaussian_cartesian_modes_to_mass_weighted(d.normal_modes,mass) for d in (initial,final)]
    xi,xf=[d.cartesian_coordinates_bohr-np.average(d.cartesian_coordinates_bohr,axis=0,weights=mass)
        for d in (initial,final)]
    u,_,v=np.linalg.svd((xf*mass[:,None]).T@xi)
    rotation=u@np.diag([1.,1.,np.linalg.det(u@v)])@v;xf=xf@rotation
    uf=np.einsum('tac,cd->tad',uf.reshape(3,3,3),rotation).reshape(3,9)
    shift=(uf@(np.sqrt(mass)[:,None]*(xi-xf)).ravel())*np.sqrt(CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    return HarmonicVibronicModel(initial.harmonic_frequencies_cm,final.harmonic_frequencies_cm,uf@ui.T,
        np.sqrt(final.harmonic_frequencies_cm)*shift,
        (final.total_energy_hartree-initial.total_energy_hartree)*CM_PER_HARTREE,np.array([1.,0.,0.]),np.zeros((3,3)))


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    for state in ('S1','S2'):
        z=np.load(SOURCE/f'absorption-{state}'/'model.npz')
        model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['mu'],z['gradient'])
        for operator in ('FC','FCHT'):
            out=ROOT/f'pyrone-{state}-{operator}';meta=export_fcclasses_harmonic(model,out)
            np.savez_compressed(out/'model.npz',**{k:z[k] for k in z.files})
            text=f'''$$$
PROPERTY = OPA
MODEL = AH
DIPOLE = {'FC' if operator=='FC' else 'HTi'}
DE = {meta['electronic_gap_eV']:.15g}
TEMP = 0
BROADFUN = GAU
HWHM = {50/8065.544005:.15g}
METHOD = TD
NVIB = {len(z['wi'])}
NORMALMODES = IMPLICIT
DIPDER_COORD = NORMALMODE1
ELDIP_FILE = eldip.dat
FREQ1_FILE = freq1.dat
FREQ2_FILE = freq2.dat
DUSCH_FILE = dusch.dat
DISP_FILE = disp.dat
SPCMIN = {(model.origin_cm-1000)/8065.544005:.15g}
SPCMAX = {(model.origin_cm+14000)/8065.544005:.15g}
NTIME = 32768
TIMETOT = 10000
'''
            (out/'fcc.inp').write_text(text)
    model=water_model()
    for method in ('TI','TD'):
        out=ROOT/f'water-FC-{method}';meta=export_fcclasses_harmonic(model,out)
        np.savez_compressed(out/'model.npz',wi=model.initial_frequencies_cm,wf=model.final_frequencies_cm,
            J=model.mode_map,shift=model.final_shift_dimensionless,gap=model.electronic_gap_cm,
            mu=model.transition_dipole_au,gradient=model.transition_gradient_dimensionless_au)
        (out/'fcc.inp').write_text(f'''$$$
PROPERTY = OPA
MODEL = AH
DIPOLE = FC
DE = {meta['electronic_gap_eV']:.15g}
TEMP = 298.15
BROADFUN = GAU
HWHM = {50/8065.544005:.15g}
METHOD = {method}
NVIB = 3
NORMALMODES = IMPLICIT
DIPDER_COORD = NORMALMODE1
ELDIP_FILE = eldip.dat
FREQ1_FILE = freq1.dat
FREQ2_FILE = freq2.dat
DUSCH_FILE = dusch.dat
DISP_FILE = disp.dat
SPCMIN = {(model.origin_cm-500)/8065.544005:.15g}
SPCMAX = {(model.origin_cm+12000)/8065.544005:.15g}
C1MAX = 30
C2MAX = 30
MAXINT = 1e6
''')
    (ROOT/'provenance.json').write_text(json.dumps(dict(host=socket.getfqdn(),
        source=str(SOURCE),electronic_points_added=0,matched_inputs=['frequencies','nonorthogonal mode map',
        'displacement','electronic gap','real dipole','initial-coordinate derivatives'],
        third_party_version='FCclasses3 3.0.4',source_archive_sha256=
        '3ec555fae3f6c0ae51e173d6626c042ca99ac5895720192ddb75f109219c8a85',
        source_archive_url='https://raw.githubusercontent.com/Mairon1999/FCclasses/main/fcclasses3-3.0.4.tar.gz',
        acquisition_note='Public mirror; official distribution website timed out. No upstream signature available.'),indent=2)+'\n')


if __name__=='__main__':main()
