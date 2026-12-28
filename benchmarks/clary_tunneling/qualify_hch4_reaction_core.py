"""Frozen methane qualification of reaction-energy and path-length core constraints.

All state, rotor, reactant and completion calculations reuse existing owners.
Only the declared local spatial-core construction changes. Run on Mac Studio.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import pickle
import subprocess
import time
import numpy as np
from matrix_kinetics.reaction_path_core import ReactionAsymmetricCore,PathLengthShearedCore
from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
from matrix_kinetics.advanced_tunneling import SCTPath
from matrix_kinetics.switched_continuation import SwitchedPathContinuation
from matrix_kinetics.quartic_path_core import constant_mass_coordinate
import qualify_hch4_switch as owner
from freeze_reference_sctst_sct import complete_statistics
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy,transition_state_hdc_polynomial_energy
from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_rovib.native_rotor import NativeRotorParameters,rotational_hamiltonian
import matrix_rovib.native_rotor as rotor_owner
from scipy.constants import h,k,atomic_mass
from scipy.special import logsumexp


def run(cache,inputs,output,subdivisions,energy_nodes,geometry_nodes,export_inputs_only=False,temperatures=None):
    host=subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()
    if host!='Mac Studio di Vincenzo':raise RuntimeError('verified Mac Studio required')
    start=time.perf_counter();owner.REPORT=cache
    T=np.array([150.,200.,250.,300.] if temperatures is None else temperatures,float);beta=1.438776877/T
    if T.ndim!=1 or not len(T) or not np.all(np.isfinite(T)) or np.any(T<=0) or np.any(np.diff(T)<=0):
        raise ValueError('ordered positive finite temperatures required')
    packet=json.loads((inputs/'partition.json').read_text())
    snapshot=inputs/'prepared.npz'
    if snapshot.exists():
        frozen=np.load(snapshot)
        raw={key:frozen[key] for key in ['occupation_states','A_cm','B_cm','C_cm','TS_rotation_energies_cm','TS_rotation_weights']}
        keep=frozen['keep'];states=raw['occupation_states'][keep];values=frozen['values']
        path=SCTPath(frozen['arc'],values[:,0],frozen['mass'],frozen['turn'],frozen['curvature'],
                     'native_regularized_HDC_path','HCH4:SMITH:C3v','curvilinear_surface',True)
        bath=HDCPolynomialEnergy(float(frozen['bath_zero']),frozen['bath_nu'],frozen['bath_x'])
        weights=frozen['weights']
    else:
        raw,keep,states,beta,path,values=owner.prepare_channels(T)
        reference=pickle.loads((inputs/'saddle.pickle').read_bytes())
        bath=replace(transition_state_hdc_polynomial_energy(reference,0.),zero_point_cm=saddle_channel_ground_energy(reference,0.))
        if bath.y_tensor_cm is not None:raise ValueError('snapshot requires explicit extension for higher occupation tensors')
        weights=np.load(inputs/'frozen.npz')['frozen_WL_occupation_weights']
        np.savez_compressed(snapshot,**{key:raw[key] for key in ['occupation_states','A_cm','B_cm','C_cm','TS_rotation_energies_cm','TS_rotation_weights']},
            keep=keep,values=values,arc=path.arc_bohr_sqrt_amu,mass=path.effective_mass_ratio,
            turn=path.turning_distance_bohr_sqrt_amu,curvature=path.curvature_norm,
            bath_zero=bath.zero_point_cm,bath_nu=bath.fundamentals_cm,bath_x=bath.x_matrix_cm,weights=weights)
    if export_inputs_only:return
    r=packet['reactant_field'];rp=HDCPolynomialEnergy(r['zero_point_cm'],r['fundamentals_cm'],r['x_matrix_cm'])
    rq=matched_occupation_partition(rp,inverse_temperatures=beta,max_total_quanta=8,max_partition_states=30000)
    pars=NativeRotorParameters(*packet['reactant_rotation']['constants_MHz'])
    re,rw=[],[]
    for J in range(packet['reactant_rotation']['maximum_J']+1):
        levels=(rotor_owner.rotational_energy_levels(pars,J) if hasattr(rotor_owner,'rotational_energy_levels') else np.linalg.eigvalsh(rotational_hamiltonian(pars,J)))
        re.extend(levels/29979.2458);rw.extend(np.full(len(levels),(2*J+1)/12))
    logden=np.array(rq['log_partition'])+logsumexp(np.log(rw)[None,:]-beta[:,None]*np.array(re),axis=1)
    mh=1.00782503223;mr=12+4*mh;mu=mh*mr/(mh+mr)*atomic_mass
    volume=1.5*np.log(h*h/(2*np.pi*mu*k*T))+np.log(1e6)
    R0=9707.553918584224;P0=9586.224966119888
    names=['archived_symmetric','reaction_energy','reaction_energy_and_path_lengths']
    if geometry_nodes:names.append('reaction_energy_and_equal_energy_IRC')
    thermal=np.zeros((len(keep),len(names),len(T)))
    completed_baseline=output/f'constrained_thermal_s{subdivisions}_e{energy_nodes}.npz'
    if geometry_nodes and completed_baseline.exists():
        thermal[:,:3]=np.load(completed_baseline)['thermal']
    nodes,qw=np.polynomial.legendre.leggauss(energy_nodes);nodes,qw=(nodes+1)/2,qw/2
    x=constant_mass_coordinate(path);lengths=(-x[0],x[-1]);ground={}
    for col,j in enumerate(np.flatnonzero(keep)):
        abc=[float(raw[key][j]) for key in ['A_cm','B_cm','C_cm']]
        energy_core=ReactionAsymmetricCore(*abc,reaction_energy_cm=P0-R0)
        cores=[ActionEquivalentEckartCore(*abc),energy_core,
               PathLengthShearedCore(energy_core,left_length=lengths[0],right_length=lengths[1])]
        if geometry_nodes:
            cores.append(PathLengthShearedCore.from_reaction_path(energy_core,replace(path,adiabatic_potential_cm=values[:,col]),geometry_nodes=geometry_nodes))
        for index,core in enumerate(cores):
            if geometry_nodes and completed_baseline.exists() and index<3:continue
            model=SwitchedPathContinuation(replace(path,adiabatic_potential_cm=values[:,col]),core)
            edges=np.unique(np.r_[x,0.,-np.array(model.windows[0]),model.windows[1]])
            grid=np.unique(np.r_[edges[-1],(edges[:-1,None]+np.diff(edges)[:,None]*np.arange(subdivisions)/subdivisions).ravel()])
            V=model.potential(grid)
            thermal[j,index]=owner.thermal_flux(grid,V,nodes,qw,beta,R0,np.sqrt(2/owner.kinetic_scale_cm()))
            if col==0:ground[names[index]]=model.metadata()
        if col%500==0:print('channels',col,'/',sum(keep),flush=True)
    d=dict(T=T,states=raw['occupation_states'],weights=weights,model=bath,maximum=5,keep=keep,
           rotation_energy=raw['TS_rotation_energies_cm'],rotation_weights=raw['TS_rotation_weights'],
           logden=logden,logvolume=volume,origin=R0,case='HCH4')
    result=complete_statistics(d,np.array([R0,R0+10]),np.zeros((len(keep),len(names),2)),save_spectra=False,thermal_integrals=thermal)
    report=dict(temperatures_K=T,names=names,units='cm3 molecule^-1 s^-1',reaction_energy_cm=P0-R0,
                path_lengths_constant_mass_bohr_sqrt_u=lengths,physical_IRC_lengths_bohr_sqrt_u=(-path.arc_bohr_sqrt_amu[0],path.arc_bohr_sqrt_amu[-1]),
                statistics=result,ground_metadata=ground,subdivisions=subdivisions,energy_nodes=energy_nodes,geometry_nodes=geometry_nodes,
                elapsed_s=time.perf_counter()-start,compute_host=host,new_source_calls=0,
                scope='Common frozen 4004-channel support, full frozen WL measure, matched positive occupation completion and quantum rotor partitions; canonical rates, same finite physical path')
    def serial(a):
        if isinstance(a,np.ndarray):return a.tolist()
        if isinstance(a,np.generic):return a.item()
        if isinstance(a,dict):return {k:serial(v)for k,v in a.items()}
        if isinstance(a,(list,tuple)):return [serial(v)for v in a]
        return a
    output.mkdir(parents=True,exist_ok=True)
    suffix=f'_g{geometry_nodes}' if geometry_nodes else ''
    (output/f'constrained_rates_s{subdivisions}_e{energy_nodes}{suffix}.json').write_text(json.dumps(serial(report),indent=2)+'\n')
    np.savez_compressed(output/f'constrained_thermal_s{subdivisions}_e{energy_nodes}{suffix}.npz',thermal=thermal)
    print('rates',result['rates'].tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,required=True);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--subdivisions',type=int,default=4);p.add_argument('--energy-nodes',type=int,default=192);p.add_argument('--geometry-nodes',type=int,default=0);p.add_argument('--export-inputs-only',action='store_true');p.add_argument('--temperatures',type=float,nargs='+');a=p.parse_args();run(a.cache,a.inputs,a.output,a.subdivisions,a.energy_nodes,a.geometry_nodes,a.export_inputs_only,a.temperatures)
