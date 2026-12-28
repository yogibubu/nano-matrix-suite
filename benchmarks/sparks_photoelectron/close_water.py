"""Reuse accepted water checkpoints to form fixed-photon photoelectron spectra."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants
from matrix_sparks import ContinuumDipoleTable, fixed_photon_photoelectron_lines, continuum_fc_ht_operator_bank
from matrix_sparks.execution import require_compute_host
from matrix_sparks.continuum import RealSphericalChannels
from matrix_trinity import HarmonicVibronicModel
from matrix_trinity.vibronic_variational import harmonic_overlap_matrix
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data

CM=219474.6313705
EV=physical_constants['Hartree energy in eV'][0]

def load_coefficients(folder):
    with np.load(folder/'center.npz') as a:
        c=a['amplitudes']; e=a['energies']
    h=np.stack([np.load(folder/f'derivative-mode{i:02d}.npz')['first'] for i in range(1,4)],axis=-1)
    return e,np.concatenate([c[...,None],h],axis=-1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--continuum',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'summary.json').exists():
        raise FileExistsError('Preserve completed output')
    r=a.root
    basis_id=hashlib.sha256((r/'derivative-results/normal-derivatives-h002/plan.json').read_bytes()).hexdigest()
    continuum_e,coeff=load_coefficients(a.continuum)
    table=ContinuumDipoleTable(continuum_e,coeff)
    np.savez_compressed(a.output/'continuum.npz',energies_hartree=continuum_e,coefficients=coeff,operator_basis_id=np.array(basis_id),channels=np.array([(l,m) for l in range(8) for m in range(-l,l+1)]))
    source=r/'water-internal-dvr-closeout/calculations/outer-N28-Q60'
    result=json.loads((source/'result.json').read_text())
    with np.load(source/'contractions.npz') as data: dvr_moments=data['operator_overlaps']
    refs={n:read_gaussian_vibronic_data(r/'h2o-rdsd'/f'{n}_rdsd_jun.fchk') for n in ('h2o','h2o_plus')}
    gap=refs['h2o_plus']['energy_hartree']-refs['h2o']['energy_hartree']
    nuclear={}
    dvr_initial=result['energies_cm']['h2o_rdsd_jun'][0]
    dvr_final=np.array(result['energies_cm']['h2o_plus_rdsd_jun'])
    nuclear['ZAFF_DVR']=(gap+(dvr_final-dvr_initial)/CM,dvr_moments,
                         np.array(result['excitation_cm']),result['assignments'])
    q=json.loads((r/'water-fcht-l7-coarse/qualification.json').read_text())
    wi=np.array(q['initial_frequencies_cm']);wf=np.array(q['final_frequencies_cm'])
    model=HarmonicVibronicModel(wi,wf,q['mode_map'],q['final_shift_dimensionless'],q['origin_cm']-.5*(wf.sum()-wi.sum()),[0.,0.,0.],np.zeros((3,3)))
    with np.load(r/'water-fcht-l7-coarse/ti.npz') as data:
        states=data['final_quanta']; excitation=states@wf
        binding=(q['origin_cm']+excitation)/CM
        keep=(21.218/EV-binding>=continuum_e[0]) & (21.218/EV-binding<=continuum_e[-1])
        states=states[keep];excitation=excitation[keep];binding=binding[keep]
        retained=data['strengths'][:,3,keep].sum(axis=-1)/data['sum_rules'][:,3]
        original_fcht=data['strengths'][:,3,keep]
    initial=np.vstack([np.zeros((1,3),dtype=int),np.eye(3,dtype=int)])
    overlaps,diag=harmonic_overlap_matrix(model,initial,states)
    gf_moments=overlaps[:,1:]/np.sqrt(2)
    transform=np.array(q['gaussian_to_initial_gf_normals'])
    moments=np.column_stack([overlaps[:,0],gf_moments@transform.T+overlaps[:,0,None]*np.array(q['initial_property_shift_gaussian_q'])])
    old_e,old_coeff=load_coefficients(r/'derivatives-l7-coarse')
    rebuilt=np.array([np.einsum('ta,ab,tb->t',moments,continuum_fc_ht_operator_bank(c[...,0],c[...,1:]).forms[3],moments.conj()).real for c in old_coeff])
    regression=float(np.max(abs(rebuilt-original_fcht)))
    if regression>1e-11:
        raise ValueError('Harmonic moment transport does not reproduce archived total FCHT strengths')
    harmonic_assignments=[dict(target=row.tolist(),level=i) for i,row in enumerate(states)]
    nuclear['Harmonic']=(binding,moments,excitation,harmonic_assignments)
    summary=dict(host=host,photon_energy_ev=21.218,electronic_gap_ev=gap*EV,
        electronic_model='NR2/jun-cc-pVTZ Dyson; current rDSD density; local LB94 with explicit 10-15 bohr XC tail',
        new_electronic_jobs=0,harmonic_moment_FCHT_regression_absolute=regression,
        operator_expansion_reference='original neutral rDSD Gaussian geometry for both nuclear models; full FCHT is invariant under the archived affine tangent transport',continuum_lmax=7,channel_multiplicity=2,spin_convention='two orthogonal doublet-ion spin components for closed-shell spatial removal pole',continuum_energies_hartree=continuum_e.tolist(),
        harmonic_fixed_energy_retained_fractions=retained.tolist(),models={},
        interpolation={},source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source/'result.json',source/'contractions.npz',r/'water-fcht-l7-coarse/qualification.json']})
    for name,(binding,moments,excitation,assignments) in nuclear.items():
        answer=fixed_photon_photoelectron_lines([21.218/EV],binding,moments,table,channel_multiplicity=2.,
            angular_channels=RealSphericalChannels([(l,m) for l in range(8) for m in range(-l,l+1)]),residual_charge=1.)
        np.savez_compressed(a.output/f'{name}-nuclear.npz',transition_energies_hartree=binding,nuclear_moments=moments,operator_basis_id=np.array(basis_id))
        np.savez_compressed(a.output/f'{name}-lines.npz',**{k:v for k,v in answer.items() if isinstance(v,np.ndarray)},excitation_cm=excitation)
        # Constant-electron-energy approximation uses the same photon factor.
        center_e=np.full(len(binding),21.218/EV-binding[0])
        constant=lambda e: np.repeat(table(center_e[:1]),len(e),axis=0)
        reference=fixed_photon_photoelectron_lines([21.218/EV],binding,moments,constant,channel_multiplicity=2.)
        sig=answer['cross_sections_Mb'][0]
        summary['models'][name]=dict(origin_ev=float(binding[0]*EV),transition_count=len(binding),
            summed_cross_sections_Mb=sig.sum(axis=-1).tolist(),
            summed_constant_electron_energy_cross_sections_Mb=reference['cross_sections_Mb'][0].sum(axis=-1).tolist(),
            bands=[dict(item,excitation_cm=float(excitation[item['level']]),
                        binding_energy_ev=float(binding[item['level']]*EV),
                        cross_sections_Mb=sig[:,item['level']].tolist(),beta=float(answer['beta'][0,item['level']])) for item in assignments],
            nuclear_FC_factors=abs(moments[:,0])**2)
        # Midpoints are independent direct electronic-continuum evaluations.
        coarse=ContinuumDipoleTable(continuum_e[::2],coeff[::2])
        mid=continuum_e[1::2]
        predicted=coarse(mid);exact=coeff[1::2]
        values=[]
        for actual,approx in zip(exact,predicted):
            exact_d=np.einsum('sca,ta->tsc',actual,moments)
            approx_d=np.einsum('sca,ta->tsc',approx,moments)
            true=np.sum(abs(exact_d)**2,axis=(1,2));guess=np.sum(abs(approx_d)**2,axis=(1,2))
            values.append(dict(maximum_relative_strength_change=float(np.max(abs(guess-true)/np.maximum(true,1e-30))),
                               summed_relative_strength_change=float(abs(guess.sum()-true.sum())/true.sum())))
        summary['interpolation'][name]=dict(step_hartree=.01,midpoint_checks=values,
            maximum_amplitude_relative_norm=float(max(np.linalg.norm(x-y)/np.linalg.norm(x) for x,y in zip(exact,predicted))),
            adopted_step_hartree=.005)
    def serial(x):
        if isinstance(x,np.ndarray):return x.tolist()
        raise TypeError(type(x).__name__)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2,default=serial)+'\n')
    print(json.dumps(summary,indent=2,default=serial))
if __name__=='__main__':main()
