"""Reproducible H2CO C1/Wagner controls and literature comparison, laptop only.

Scalar-channel transmission tests are explicitly separate from the previously
completed all-state SCTST statistical model. No partial hybrid is called a
complete rate. The unmodified published Wagner Fortran is the comparator.
"""
import json,time
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.special import expit
from scipy.integrate import simpson
from scipy.optimize import minimize
from complete_h2co_path import DIRECTORY
from qualify_complete_h2co_rates import REPORT,TEMPERATURES,serial,FormaldehydeSurface,MASSES,CM_PER_HARTREE,SonicVPT2Input
from qualify_public_pes import gradient,hessian,BOHR_ANG
from matrix_gf.tiered_anharmonic import acquire_tiered_anharmonic
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_kinetics.advanced_tunneling import SCTPath,kinetic_scale_cm
from matrix_kinetics.path_continuation import C1PathContinuation,ActionEquivalentEckartCore
from matrix_kinetics.rates import C_CM_S,HC_OVER_KB_CM_K
from wagner2013_reference import evaluate as wagner,SHA256

OUTPUT=REPORT/'h2co_c1_wagner_literature.json'


def load_path(spacing):
    record=json.loads((DIRECTORY/f'ground_path_{spacing:g}_0.6.json').read_text())
    s=np.array(record['arc_bohr_sqrt_amu'])
    path=SCTPath(s,record['adiabatic_potential_cm'],record['effective_mass_ratio'],np.ones(len(s)),
        record['curvature_norm'],'unregularized_perturbative_transverse_ground_state',
        'WHB2017:H2CO:Cs:anharmonic','curvilinear_surface',True)
    core=ActionEquivalentEckartCore(**{k+'_cm':v for k,v in record['ground_normal_form'].items()})
    return path,core,record


def products():
    cache=REPORT/'h2co_product_ground_threshold.json'
    if cache.exists():return json.loads(cache.read_text())
    pes=FormaldehydeSurface();previous=json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    zero=pes(np.array(previous['minimum']['xyz_A']))
    mu=np.array([MASSES[2]*MASSES[3]/sum(MASSES[2:]),MASSES[0]*MASSES[1]/sum(MASSES[:2])])
    def geometry(r):
        # COHH; separated diatomic centres at 15 A, both bonds along x.
        xyz=np.zeros((4,3));xyz[0,0]=-r[1]*MASSES[1]/sum(MASSES[:2])
        xyz[1,0]=r[1]*MASSES[0]/sum(MASSES[:2])
        xyz[2,0]=15-r[0]/2;xyz[3,0]=15+r[0]/2
        return xyz
    sol=minimize(lambda r:pes(geometry(r)),[.74,1.13],method='L-BFGS-B',bounds=[(.6,.9),(1.,1.3)],options={'ftol':1e-14,'gtol':1e-7})
    r0=sol.x
    energy=lambda q:pes(geometry(r0+np.array(q)*BOHR_ANG/np.sqrt(mu)))/627.5094740631
    grad=lambda q:gradient(energy,q,h=2e-4)
    hess=lambda q:hessian(energy,q,h=5e-4)
    scans=[acquire_tiered_anharmonic(energy,grad,hess,np.zeros(2),reaction_mode=0,primary_modes=(1,),steps=h) for h in [.04,.06]]
    tensors=[(.06**2*scans[0][k]-.04**2*scans[1][k])/(.06**2-.04**2) for k in ['cubic','quartic']]
    if any(not np.all(np.isfinite(x)) for x in tensors):raise ValueError('incomplete product field')
    field=SonicVPT2Input(hess(np.zeros(2)),*tensors,np.eye(2),np.zeros((2,2,2)),np.zeros((2,2,2,2)),0.,'semidiagonal_model')
    zpe=anharmonic_zero_point_energy(field)
    electronic=(pes(geometry(r0))-zero)*349.755088066
    out=dict(source='same unmodified WHB2017 analytic PES; finite two-diatomic field',
        separation_A=15.,bond_lengths_A=r0,electronic_cm=electronic,ground=zpe,
        threshold_cm=electronic+zpe['zero_point_cm'],gradient_hartree=float(max(abs(grad(np.zeros(2))))))
    cache.write_text(json.dumps(serial(out),indent=2)+'\n');return serial(out)


def lower_missing_bound(model,floor,reactant_ground,beta,factor,*,spatial_step=.001,energy_step=5.):
    """Positive lower Riemann bound on action, hence upper missing flux.

    The retained barrier is monotone on either side of zero. Each spatial
    cell uses min(V_left,V_right); include zero and all C1 boundaries. Thus
    the true action contains at least this known finite-path contribution,
    regardless of the unacquired positive forbidden action outside the path.
    P_upper(E_hi) bounds the whole energy bin; its Boltzmann integral is exact.
    This is a bound within connected scalar SCT, not on resonant dynamics.
    """
    breaks=[0.]
    for join in model.joins:breaks.extend([join['core_x'],join.get('bridge_outer_x',join['core_x'])])
    x=np.unique(np.r_[np.linspace(model.left,model.right,int(np.ceil((model.right-model.left)/spatial_step))+1),breaks])
    values=model.potential(x);minimum=np.minimum(values[:-1],values[1:]);width=np.diff(x)
    e=np.r_[np.arange(reactant_ground,floor,energy_step),floor]
    probabilities=[]
    for group in np.array_split(e[1:],max(1,int(np.ceil((len(e)-1)/256)))):
        lower=np.sqrt(2*np.maximum(minimum[None,:]-group[:,None],0.)/kinetic_scale_cm())@width
        probabilities.extend(expit(-2*lower))
    weight=np.exp(-e[:-1,None]*beta)*(-np.expm1(-np.diff(e)[:,None]*beta))/beta
    return factor*(np.array(probabilities)[:,None]*weight).sum(axis=0)


def run(energy_step=10.):
    start=time.perf_counter();stat=json.loads((REPORT/'h2co_complete_sctst_constants.json').read_text())
    qR=np.array(stat['log_reactant_SAM_partition']);beta=HC_OVER_KB_CM_K/TEMPERATURES
    # Same rigid rotor factor as in the full statistical model, no recalibration.
    from produce_complete_h2co_constants import get_normal_form
    from matrix_kinetics.advanced_tunneling import miller_hdc_thermal_flux
    qual=json.loads((REPORT/'complete_h2co_rate_qualification.json').read_text())
    R0=qual['reactant']['ground']['zero_point_cm'];P=products();P0=P['threshold_cm']
    full=miller_hdc_thermal_flux(get_normal_form(),action_interval=[-18.,18.],temperatures_K=TEMPERATURES,
        max_total_quanta=6,reactant_floor_cm=R0,log_reactant_partition=qR,
        method='enumeration',action_points=1025,occupation_tail='matched_spt')
    rot=np.array(stat['exact_small_system_control_rate_s1'])/full['rates_s1']
    factor=C_CM_S*np.exp(-qR)*rot
    rows=[];baseline=None
    for spacing in [.05,.025,.0125,.00625]:
        if not (DIRECTORY/f'ground_path_{spacing:g}_0.6.json').exists():continue
        p,core,record=load_path(spacing)
        for tolerance in ([5.,10.,20.] if spacing<=.0125 else [10.]):
            try: model=C1PathContinuation(p,core,contact_tolerance_cm=tolerance)
            except ValueError as e:
                rows.append(dict(spacing_A_sqrt_amu=spacing,contact_tolerance_cm=tolerance,rejected=str(e)));continue
            floor=max(p.adiabatic_potential_cm[0],p.adiabatic_potential_cm[-1])+1e-5
            # Include the top and bridge energies explicitly in the 10 cm-1
            # quadrature grid. All three kernels use exactly these energies.
            energies=np.unique(np.r_[np.arange(floor,core.A_cm,energy_step),core.A_cm,np.arange(core.A_cm+energy_step,90000,energy_step)])
            deficit=energies-core.A_cm;I=2*deficit/(core.B_cm+np.sqrt(np.maximum(core.B_cm**2+4*core.C_cm*deficit,0.)))
            local=expit(2*np.pi*I)
            below=energies<core.A_cm
            theta=np.array([model.action(E,order=32) for E in energies[below]])
            hybrid=local.copy();hybrid[below]=expit(-2*theta)
            author=wagner(barrier_cm=core.A_cm-R0,frequency_cm=core.B_cm,C_cm=core.C_cm,
                reverse_barrier_cm=core.A_cm-P0,energies_above_reactant_cm=energies[below]-R0)
            arrays={'SCTST':local,'SCTST_SCT_C1':hybrid}
            for name,key in [('Wagner','probability'),('Wagner_threshold','threshold_probability')]:
                arrays[name]=local.copy();arrays[name][below]=author[key]
            rates={name:factor*simpson(value[:,None]*np.exp(-energies[:,None]*beta),x=energies,axis=0) for name,value in arrays.items()}
            # A monotone scalar barrier gives P(E)<=P(floor) below the physical
            # path support. This explicit bound must NOT be silently discarded.
            missing=lower_missing_bound(model,floor,R0,beta,factor)
            row=dict(spacing_A_sqrt_amu=spacing,contact_tolerance_cm=tolerance,metadata=model.metadata(),
                common_energy_floor_cm=floor,ground_channel_rates_common_support_s1=rates,
                lower_missing_ground_flux_upper_bound_s1=missing,
                lower_missing_bound='positive Riemann lower action over the known connected barrier, positive energy-bin upper flux; dx<=.001 and dE<=5 cm-1',
                maximum_endpoint_derivative_difference=endpoint_derivative_error(model),
                quadrature_action_order32_64_max_difference=max(abs(model.action(E,order=32)-model.action(E,order=64)) for E in energies[below][::97]))
            rows.append(row)
            if spacing==.00625 and tolerance==10. and energy_step==10.:
                np.savez_compressed(REPORT/'h2co_ground_c1_wagner_transmission.npz',energies_cm=energies,**arrays)
                baseline=row
            print('C1 control',spacing,tolerance,{k:v.tolist() for k,v in rates.items()},flush=True)
    # Troe Eq.39 is a high-pressure MOLECULAR-product estimate, including
    # channel branching; it is not an exact same-PES tight-TS reference.
    reference=3.7e13*np.exp(-36220./TEMPERATURES)
    ratio=np.array(stat['rate_s1'])/reference
    out=dict(schema='matrix.h2co.c1_wagner_literature.v1',machine='local laptop',temperatures_K=TEMPERATURES,
        products=P,energy_step_cm=energy_step,ground_channel_controls=rows,
        ground_comparison_scope='same scalar channel, same A/B/C, thresholds, common energy support, reactant partition and B0 rotor ratio; NOT complete hybrid constants',
        full_SCTST_rate_s1=stat['rate_s1'],Troe2005_Eq39_molecular_high_pressure_s1=reference,
        full_SCTST_over_Troe=ratio,
        Troe_reference_scope='rough high-pressure molecular-product estimate; NOT a low-temperature tunneling benchmark; values below 1400 K are explicitly extrapolations',
        Troe_extrapolated_below_combustion_range=(TEMPERATURES<1400),
        literature=[dict(doi='10.1098/rsta.2016.0194',role='same MRCI/cc-pVTZ fitted PES; TS3 direct ab initio barrier 30168 cm-1; fit is distinct from that direct point; trajectory products are not k(T)'),
            dict(doi='10.1021/jp051027d',role='Eq39 high-pressure molecular-product estimate; includes multichannel physics; not same-PES exact tight-TS reference',formula='3.7e13 exp(-36220 K/T) s^-1',source_url='https://doi.org/10.1021/jp051027d'),
            dict(doi='10.1021/jp0665675',role='refined low-pressure and rotational-channel analysis; cannot compare its bimolecular low-pressure coefficient directly with our s^-1 k'),
            dict(doi='10.1021/jp409720s',role='unmodified published three-Eckart code; both threshold options retained',source_sha256=SHA256),
            dict(doi='10.1021/jp982962m',role='different HF/MCSCF surfaces; NIST tabulates 1.51e14 exp(-423207 J/mol/RT), but correspondence to the reported 83.22 kcal MCSCF barrier is unresolved; not used as an accuracy target'),
            dict(doi='10.1007/s00894-019-4113-5',role='2019 TST/SCT on CBS-QB3-related surface; reported total singlet rate includes three pathways, not a direct tight-TS benchmark')],
        complete_hybrid_rate_qualified=False,absolute_accuracy_qualified=False,
        elapsed_s=time.perf_counter()-start)
    destination=OUTPUT if energy_step==10 else OUTPUT.with_name(OUTPUT.stem+f'_energy{energy_step:g}.json')
    destination.write_text(json.dumps(serial(out),indent=2,allow_nan=False)+'\n')
    return out


def endpoint_derivative_error(model):
    errors=[]
    for join in model.joins:
        for x in [join['core_x'],join.get('bridge_outer_x',join['core_x'])]:
            h=1e-7
            errors.append(abs(float((model.potential(x)-model.potential(x-h))/h-(model.potential(x+h)-model.potential(x))/h)))
    return max(errors)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--energy-step',type=float,default=10.)
    args=parser.parse_args()
    if args.energy_step<=0:raise ValueError('positive energy step required')
    run(args.energy_step)
