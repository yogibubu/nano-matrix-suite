"""Anharmonic reagent and quantum rotational inputs on the verified host."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_benchmark import NN1,MASS,BOHR_ANG,save,verified_host
import numpy as np
from scipy.special import logsumexp
from scipy.constants import h,k,atomic_mass,c
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_rovib.native_rotor import NativeRotorParameters,rotational_energy_levels


def prepare(source,output):
    verified_host();folder=output/'statistics';folder.mkdir(exist_ok=True)
    data=json.loads((output/'stationary.json').read_text())
    pes=NN1(source,output/'build');reference=np.array(data['reactant_geometry_angstrom'])
    T=np.array([150.,170.,200.,250.,300.,400.,600.]);beta=1.4387768775039338/T
    cachefile=folder/'diatomic_energy_packets.json'
    cache=json.loads(cachefile.read_text()) if cachefile.exists() else {}
    results=[];logq=np.zeros(len(T));zpe=0.;rotq=np.zeros(len(T))
    for name,pair,symmetry in [('OH',(0,1),1),('H2',(2,3),2)]:
        a,b=pair;r0=np.linalg.norm(reference[b]-reference[a]);axis=(reference[b]-reference[a])/r0
        mu=MASS[a]*MASS[b]/(MASS[a]+MASS[b]);derivatives=[]
        def energy(delta):
            key=name+format(delta,'+.8f')
            if key not in cache:
                x=reference.copy();x[b]=reference[a]+(r0+delta)*axis
                cache[key]=pes.hartree(x);save(cachefile,cache)
            return cache[key]
        for step in (.006,.009,.012):
            em2,em,e0,ep,ep2=[energy(t*step) for t in (-2,-1,0,1,2)]
            derivatives.append(np.array([(em2-8*em+8*ep-ep2)/(12*step),
                (-ep2+16*ep-30*e0+16*em-em2)/(12*step**2),
                (ep2-2*ep+2*em-em2)/(2*step**3),
                (em2-4*em+6*e0-4*ep+ep2)/step**4]))
        controls=[]
        for i in range(2):
            s1,s2=(.006,.009,.012)[i:i+2]
            tensor=(s2*s2*derivatives[i]-s1*s1*derivatives[i+1])/(s2*s2-s1*s1)
            field=SonicVPT2Input(np.array([[tensor[1]]]),np.array([[[tensor[2]]]]),
                np.array([[[[tensor[3]]]]]),np.array([[BOHR_ANG**2/mu]]),
                np.zeros((1,)*3),np.zeros((1,)*4),0.,'semidiagonal_model')
            anh=solve_sonic_hdcpt2(field,temperatures_K=tuple(T),partition_model='oscillator')
            ground=anharmonic_zero_point_energy(field)
            model=HDCPolynomialEnergy(ground['zero_point_cm'],anh.fundamentals_cm,anh.x_matrix_cm)
            partition=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=6)
            controls.append(dict(step_pair_A=[s1,s2],harmonic_frequency_cm=anh.harmonic_frequencies_cm,
                fundamental_cm=anh.fundamentals_cm,x_matrix_cm=anh.x_matrix_cm,
                zero_point_cm=ground['zero_point_cm'],partition=partition,radial_gradient_hartree_per_A=tensor[0]))
        difference=abs(controls[1]['zero_point_cm']-controls[0]['zero_point_cm'])
        if difference>1.:raise ValueError('diatomic derivative controls exceed 1 cm-1')
        zpe+=controls[0]['zero_point_cm']
        # Shared matched partition stores absolute energies, including ZPE.
        for key in ('log_partition','log_partition_statistical'):
            if key in controls[0]['partition']:
                logq+=np.array(controls[0]['partition'][key]);break
        else:
            raise ValueError('inspect matched partition output: logarithmic partition is missing')
        B=h/(8*np.pi**2*mu*atomic_mass*(r0*1e-10)**2)/(c*100)
        j=np.arange(81);levels=B*j*(j+1);weights=(2*j+1)/symmetry
        qr=logsumexp(np.log(weights)[None,:]-beta[:,None]*levels,axis=1);rotq+=qr
        results.append(dict(name=name,field_controls=controls,maximum_ZPE_control_difference_cm=difference,
            rotational_constant_cm=B,rotational_symmetry_number=symmetry,rotation_log_partition=qr))
    x=np.array(data['coordinates_angstrom']);x-=np.average(x,axis=0,weights=MASS)
    inertia=np.eye(3)*np.sum(MASS[:,None]*x*x)-np.einsum('i,ij,ik->jk',MASS,x,x)
    moments=np.linalg.eigvalsh(inertia);ABC=h/(8*np.pi**2*moments*atomic_mass*1e-20)*1e-6
    params=NativeRotorParameters(*ABC);levels=[];weights=[]
    for J in range(81):
        e=rotational_energy_levels(params,J)/29979.2458
        levels.extend(e);weights.extend(np.full(len(e),2*J+1))
    levels=np.array(levels);weights=np.array(weights)
    np.savez_compressed(folder/'quantum_rotation_spectra.npz',TS_energies_cm=levels,TS_weights=weights)
    # The NN1 spin-free OH zero is the center of the two spin-orbit states.
    spin=np.logaddexp(beta*70.,-beta*70.)
    transl_mu=(MASS[:2].sum()*MASS[2:].sum()/MASS.sum())*atomic_mass
    volume=1.5*np.log(h*h/(2*np.pi*transl_mu*k*T))+np.log(1e6)
    save(folder/'reagent_statistics.json',dict(temperatures_K=T,diatomics=results,
        total_reagent_ZPE_cm=zpe,absolute_vibrational_log_partition=logq,
        quantum_rotational_log_partition=rotq,electronic_spin_orbit_log_partition=spin,
        complete_reagent_log_partition=logq+rotq+spin,
        translational_log_volume_cm3=volume,TS_rotational_moments_amu_A2=moments,
        matched_reagent_partition=True,empirical_barrier_shift_cm=0.,
        source_sha256=pes.hashes,reference_PES='NN1'))
    print('reagent ZPE',zpe,'rotation spectrum',len(levels),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();prepare(a.source,a.output)
