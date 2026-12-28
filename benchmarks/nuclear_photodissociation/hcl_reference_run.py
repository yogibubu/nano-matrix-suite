"""Preliminary vibrational HCl reference from the frozen public 2021 tables.

This is an independent nuclear-continuum exercise, not a rotationally complete
reproduction of Duo. Original tabulated curves are retained by natural cubic
splines; no electronic data or fitted spectral shifts are introduced.
"""
from pathlib import Path
import argparse,json,time,socket
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.constants import physical_constants
from matrix_sparks.nuclear_continuum import (
    nuclear_radial_model,bound_state_dipole_source,photodissociation_cross_section)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();start=time.perf_counter()
    data=json.loads(args.reference.read_text());tables=data['tables']
    cm_per_hartree=physical_constants['hartree-inverse meter relationship'][0]/100
    amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
    mass=1.00782503223*34.968852682/(1.00782503223+34.968852682)*amu
    left,right=1.1,30.
    curves={key:CubicSpline(np.array(t)[:,0],np.array(t)[:,1],bc_type='natural',extrapolate=False)
            for key,t in tables.items()}
    def potential(which):
        return lambda x:curves[which](x+left)/cm_per_hartree
    def dipole(x):
        r=x+left; result=np.zeros(len(r));table=np.array(tables['dipole_2_1'])
        take=(r>=table[0,0])&(r<=table[-1,0]);result[take]=curves['dipole_2_1'](r[take])
        return result[:,None]
    photons_cm=np.linspace(45000.,95000.,501)
    photons=photons_cm/cm_per_hartree
    records=[];arrays={}
    for elements in [145,193]:
        model=nuclear_radial_model(np.linspace(0,right-left,elements+1),potential('poten_2'),
            lambda x:np.zeros((len(x),1)),reduced_mass=mass,asymptote=0.,order=10)
        prepared=bound_state_dipole_source(model,potential('poten_1'),dipole,initial_asymptote=0.)
        model=prepared['model'];e0=prepared['initial_energy']
        solver=model.outgoing(method='spectral')
        density=np.array([abs(solver.evaluate(float(e0+w)).amplitudes[0,0])**2 for w in photons])
        # Two degenerate perpendicular components, isotropic orientation average.
        cross=photodissociation_cross_section(photons,density,polarization_factor=2/3)
        bohr=physical_constants['Bohr radius'][0];cross_cm2=cross*bohr**2*1e4
        peak=int(np.argmax(cross_cm2))
        records.append(dict(elements=elements,order=10,radial_functions=model.operators.basis.size,
            initial_energy_cm=float(e0*cm_per_hartree),source_dipole_norm=float(model.source_norms[0]),
            maximum_cross_section_cm2=float(cross_cm2[peak]),maximum_wavelength_nm=float(1e7/photons_cm[peak])))
        arrays[str(elements)]=cross_cm2
    difference=max(abs(arrays['193']-arrays['145']))/max(arrays['193'])
    result=dict(status='preliminary_vibrational_reference',host=socket.gethostname(),source_doi=data['source_doi'],
        reference_sha256=data['source_sha256'],reduced_mass_electron_masses=mass,
        coordinate='R-1.1 bohr, hard inner wall at R=1.1 bohr',asymptote_at_bohr=right,
        potential_representation='frozen original tables, natural cubic splines; zero exterior at 30 bohr',
        dipole_representation='original table, zero outside its supplied interval',
        rotation='omitted: radial vibrational baseline',polarization_factor=2/3,
        curves=records,grid_peak_normalized_difference=float(difference),elapsed_seconds=time.perf_counter()-start,
        literature_low_temperature_peak_cm2=3.53e-18,
        literature_comparison='2021 smoothed HCl reference; full rotational and representation matching remains required')
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    np.savez(args.output.with_suffix('.npz'),photons_cm=photons_cm,coarse_cross_section_cm2=arrays['145'],
        fine_cross_section_cm2=arrays['193'])
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
