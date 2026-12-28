"""Finite analytic-PES IRC fields for the complete H2CO kinetic calculation.

No electronic jobs or DVR grids. The published analytic PES is evaluated by
the resident finite-derivative acquisition; the frozen Cs definition is shared
by every node. Constrained transverse fields include their intrinsic metric.
"""
import argparse
import json
import time
import numpy as np

from qualify_complete_h2co_rates import (ROOT,REPORT,MASSES,FormaldehydeSurface,
    FieldProvider,saddle_definition,metric_jet,serial,SonicVPT2Input,CM_PER_HARTREE)
from start_molecular_rates import modes
from h_ch4_internal_path import adaptive_irc
from smith_cs_path import cs_transverse_modes
from matrix_gf.tiered_anharmonic import acquire_tiered_anharmonic
from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_gf.tunneling_path import InternalPathGeometry
from matrix_kinetics.advanced_tunneling import build_sct_path
from qualify_public_pes import BOHR_ANG

INITIAL_ARC=.0002
DIRECTORY=REPORT/'complete_h2co_path_seed0002'


def central_field(pes,previous,definition):
    from qualify_complete_h2co_rates import ARCHIVE
    xyz=np.array(previous['saddle']['xyz_A']);w,v=modes(pes,xyz,MASSES)
    provider=FieldProvider(pes,xyz,w,v,'internal',definition)
    archive=np.load(ARCHIVE);reference=np.load(REPORT/'tiered_irc_fields.npz')
    H=archive['internal_H'][1:,1:]
    C=reference['internal_0_reference_C'][1:,1:,1:]
    Q=reference['internal_0_reference_Q'][1:,1:,1:,1:]
    metric=metric_jet(lambda z:provider.geometry(np.r_[0.,z]),MASSES,5)
    field=SonicVPT2Input(H/CM_PER_HARTREE,C/CM_PER_HARTREE,Q/CM_PER_HARTREE,
                        *metric,'semidiagonal_model')
    ground=anharmonic_zero_point_energy(field)
    hdc=solve_sonic_hdcpt2(field,temperatures_K=(500.,1000.),partition_model='oscillator')
    from matrix_gf.tunneling_path import internal_path_geometry
    geometry=internal_path_geometry(np.zeros(6),archive['internal_H']/CM_PER_HARTREE,
        archive['internal_metric_G'],archive['internal_metric_G1'],
        cubic_hartree=reference['internal_0_reference_C']/CM_PER_HARTREE)
    return dict(xyz=xyz,arc=0.,frequencies_cm=hdc.harmonic_frequencies_cm,
        fundamentals_cm=hdc.fundamentals_cm,x_matrix_cm=hdc.x_matrix_cm,
        zero_point_cm=ground['zero_point_cm'],electronic_cm=(pes(xyz)-pes(np.array(previous['minimum']['xyz_A'])))*349.755088066,
        curvature_components=geometry.curvature_components,
        curvature_source='native_covariant_cubic_saddle_limit.v1',mass_weighted_vectors=v[:,1:],
        tangent=v[:,0],hessian=H,cubic=C,quartic=Q,
        **dict(zip(['G','G1','G2','scalar'],metric)))


def make_path(spacing=.025,extent=.6):
    from scipy.optimize import linear_sum_assignment
    from matrix_kinetics.path_continuation import ActionEquivalentEckartCore,C1PathContinuation
    from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
    from qualify_complete_h2co_rates import ARCHIVE,OUTPUT,normal_form
    source=DIRECTORY/f'path_{spacing:g}_{extent:g}.json'
    record=json.loads(source.read_text())
    if record.get('status')!='acquired':raise RuntimeError('path field acquisition is incomplete')
    previous=json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    cache=DIRECTORY/'node_0.npz'
    if not cache.exists() or 'curvature_source' not in np.load(cache):
        pes=FormaldehydeSurface();definition=saddle_definition(np.array(previous['saddle']['xyz_A']))
        np.savez(cache,**central_field(pes,previous,definition))
    central=dict(np.load(cache));nodes=[dict(np.load(ROOT/n['file'])) for n in record['nodes']]
    # Adiabatic mode identities are transported from the TS, independently
    # on each branch, by a maximum-overlap assignment in mass-weighted space.
    for sign in [-1,1]:
        last=central['mass_weighted_vectors']
        for node in sorted([n for n in nodes if sign*float(n['arc'])>0],key=lambda n:abs(float(n['arc']))):
            _,order=linear_sum_assignment(-abs(last.T@node['mass_weighted_vectors']))
            node['frequencies_cm']=node['frequencies_cm'][order]
            node['fundamentals_cm']=node['fundamentals_cm'][order]
            node['x_matrix_cm']=node['x_matrix_cm'][np.ix_(order,order)]
            node['curvature_components']=node['curvature_components'][order]
            last=node['mass_weighted_vectors'][:,order]
    nodes.append(central);nodes.sort(key=lambda n:float(n['arc']))
    geometries=[InternalPathGeometry(n['tangent'],np.zeros(12),n['curvature_components'],
        n['mass_weighted_vectors'],n['frequencies_cm'],float(np.linalg.norm(n['curvature_components'])),
        0.,'physical IRC curvature projected onto fixed-Cs intrinsic transverse modes','curvilinear_surface') for n in nodes]
    path=build_sct_path(np.array([n['arc'] for n in nodes])/BOHR_ANG,
        np.array([n['electronic_cm'] for n in nodes]),geometries,
        transverse_zero_point_cm=np.array([n['zero_point_cm'] for n in nodes]),
        basis_id='WHB2017:H2CO:Cs:anharmonic',allow_subbarrier_extrema=True)
    a=np.load(ARCHIVE);b=np.load(REPORT/'tiered_irc_fields.npz');barrier=json.loads(OUTPUT.read_text())['electronic_barrier_cm']
    nf=normal_form(a['internal_H'],b['internal_0_reference_C'],b['internal_0_reference_Q'],
        tuple(a['internal_metric_'+k] for k in ['G','G1','G2','scalar']),barrier=barrier)
    e=[saddle_channel_ground_energy(nf,i) for i in [-1,0,1]]
    A=e[1];B=(e[2]-e[0])/2;C=(e[0]+e[2])/2-e[1]
    summary=dict(schema='matrix.h2co.anharmonic_SCT_path.v1',nodes=len(nodes),
        arc_bohr_sqrt_amu=path.arc_bohr_sqrt_amu,adiabatic_potential_cm=path.adiabatic_potential_cm,
        effective_mass_ratio=path.effective_mass_ratio,curvature_norm=path.curvature_norm,
        ground_normal_form=dict(A=A,B=B,C=C),minimum_frequency_cm=float(min(n['frequencies_cm'].min() for n in nodes)),
        endpoint_energies_cm=path.adiabatic_potential_cm[[0,-1]],adiabatic_top_cm=float(max(path.adiabatic_potential_cm)),
        mode_tracking='maximum mass-weighted overlap, each branch from TS')
    try:
        rho=1.
        continuation=C1PathContinuation(path,ActionEquivalentEckartCore(A,B,C,rho),contact_tolerance_cm=10.)
        summary['C1_continuation']=continuation.metadata()
    except ValueError as error:
        summary['C1_continuation']=dict(rejected=str(error))
    (DIRECTORY/f'ground_path_{spacing:g}_{extent:g}.json').write_text(json.dumps(serial(summary),indent=2)+'\n')
    print('SCT path',summary['minimum_frequency_cm'],summary['ground_normal_form'],summary['C1_continuation'],flush=True)
    return path,nodes,nf,summary


def acquire(spacing=.025,extent=.6):
    DIRECTORY.mkdir(exist_ok=True)
    pes=FormaldehydeSurface()
    previous=json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    xyz=np.array(previous['saddle']['xyz_A']);minimum=np.array(previous['minimum']['xyz_A'])
    frequency,vectors=modes(pes,xyz,MASSES)
    definition=saddle_definition(xyz);roots=np.repeat(np.sqrt(MASSES),3)
    out=dict(schema='matrix.h2co.complete_path.v1',spacing_A_sqrt_amu=spacing,
        extent_A_sqrt_amu=extent,source='WHB2017 POTLIB H2CO',electronic_jobs=0,
        native_owners=['SMITH Cs chart','GF acquire_tiered_anharmonic','TRINITY HDCPT2 and ground_state_energy'],
        initial_arc_A_sqrt_amu=INITIAL_ARC,
        finite_plan='21 Hessian packets per constrained five-mode field, two dimensionless steps .04/.06',
        quartic_coverage='repeated-index quartics; four-distinct terms omitted',nodes=[])
    target=DIRECTORY/f'path_{spacing:g}_{extent:g}.json'
    zero=pes(minimum)
    # Sample beyond the finite curvature stencil and the displaced initial
    # condition. Never extrapolate an IRC dense solution towards the saddle.
    requested=np.arange(spacing,extent+spacing/2,spacing)
    arcs=np.unique(np.r_[.01,requested[requested>=INITIAL_ARC+.0002]])
    for sign in [-1,1]:
        sol,descent=adaptive_irc(pes,xyz,MASSES,vectors[:,0],sign,length=extent,
                               initial_arc=INITIAL_ARC,max_step=.005,rtol=5e-10,atol=5e-11)
        for arc in arcs:
            tic=time.perf_counter();cache=DIRECTORY/f'node_{sign}_{arc:.8f}.npz'
            if cache.exists():
                data=dict(np.load(cache))
            else:
                point=(sol.sol(arc)/roots).reshape(4,3)
                transverse=cs_transverse_modes(pes,point,MASSES,definition)
                w=transverse['frequencies_cm']
                if min(w)<=0:raise ValueError(f'unstable intrinsic transverse surface at {sign*arc}')
                tangent=descent(arc,sol.sol(arc))
                fullframe=np.column_stack([tangent,transverse['mass_weighted_vectors']])
                provider=FieldProvider(pes,point,np.r_[abs(frequency[0]),w],fullframe,'internal',definition)
                def insert(z):return np.r_[0.,z]
                energy=lambda z:provider.energy(insert(z))
                gradient=lambda z:provider.gradient(insert(z))[1:]
                hessian=lambda z:provider.hessian(insert(z))[1:,1:]
                scans=[acquire_tiered_anharmonic(energy,gradient,hessian,np.zeros(5),
                    reaction_mode=0,primary_modes=tuple(range(1,5)),steps=h) for h in [.04,.06]]
                cubic,quartic=[np.nan_to_num((.06**2*scans[0][key]-.04**2*scans[1][key])/(.06**2-.04**2))
                               for key in ['cubic','quartic']]
                H=scans[0]['reference_hessian']
                metric=metric_jet(lambda z:provider.geometry(insert(z)),MASSES,5)
                field=SonicVPT2Input(H/CM_PER_HARTREE,cubic/CM_PER_HARTREE,quartic/CM_PER_HARTREE,
                                    *metric,'semidiagonal_model')
                ground=anharmonic_zero_point_energy(field)
                hdc=solve_sonic_hdcpt2(field,temperatures_K=(500.,1000.),partition_model='oscillator')
                # Cartesian geometric curvature on the physical IRC, projected
                # on the intrinsic transverse basis. Units: bohr sqrt(amu).
                delta=.0002
                curvature=(descent(arc+delta,sol.sol(arc+delta))-descent(arc-delta,sol.sol(arc-delta)))/(2*delta)*BOHR_ANG
                components=transverse['mass_weighted_vectors'].T@curvature
                data=dict(xyz=point,arc=sign*arc,electronic_cm=(pes(point)-zero)*349.755088066,
                    frequencies_cm=hdc.harmonic_frequencies_cm, fundamentals_cm=hdc.fundamentals_cm,
                    x_matrix_cm=hdc.x_matrix_cm,zero_point_cm=ground['zero_point_cm'],
                    cubic=cubic,quartic=quartic,hessian=H,
                    curvature_components=components,mass_weighted_vectors=transverse['mass_weighted_vectors'],
                    tangent=tangent,**dict(zip(['G','G1','G2','scalar'],metric)),elapsed_s=time.perf_counter()-tic)
                np.savez(cache,**data)
            out['nodes'].append(dict(arc_A_sqrt_amu=float(data['arc']),file=str(cache.relative_to(ROOT)),
                electronic_cm=float(data['electronic_cm']),zero_point_cm=float(data['zero_point_cm']),
                frequencies_cm=data['frequencies_cm'],fundamentals_cm=data['fundamentals_cm'],
                elapsed_s=float(data['elapsed_s'])))
            target.write_text(json.dumps(serial(out),indent=2)+'\n')
            print('H2CO constrained field',sign*arc,'seconds',float(data['elapsed_s']),flush=True)
    out['status']='acquired';out['nodes'].sort(key=lambda n:n['arc_A_sqrt_amu'])
    target.write_text(json.dumps(serial(out),indent=2)+'\n')
    return out


def refine_central_path(spacing=.003125,extent=.6,*,inner_extent=.05,outer_spacing=.00625):
    """Merge a finite inner IRC refinement with the frozen outer field plan.

    These are evaluations of the published analytic PES, not QM jobs or a
    DVR midpoint grid. The manifest records both spacings explicitly.
    """
    if not 0<spacing<outer_spacing or not 0<inner_extent<extent:
        raise ValueError('smaller inner spacing and finite nested extents required')
    outer=json.loads((DIRECTORY/f'path_{outer_spacing:g}_{extent:g}.json').read_text())
    if outer.get('status')!='acquired':raise ValueError('frozen outer path is incomplete')
    inner=acquire(spacing,inner_extent)
    merged={round(n['arc_A_sqrt_amu'],10):n for n in outer['nodes']}
    merged.update({round(n['arc_A_sqrt_amu'],10):n for n in inner['nodes']})
    outer['nodes']=sorted(merged.values(),key=lambda n:n['arc_A_sqrt_amu'])
    outer['adaptive_sampling']=dict(inner_spacing_A_sqrt_amu=spacing,
        inner_extent_A_sqrt_amu=inner_extent,outer_spacing_A_sqrt_amu=outer_spacing)
    outer['spacing_A_sqrt_amu']=spacing
    destination=DIRECTORY/f'path_{spacing:g}_{extent:g}.json'
    destination.write_text(json.dumps(serial(outer),indent=2)+'\n')
    return outer


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--spacing',type=float,default=.025)
    parser.add_argument('--extent',type=float,default=.6)
    parser.add_argument('--inner-extent',type=float,default=.05)
    parser.add_argument('--outer-spacing',type=float,default=.00625)
    parser.add_argument('--phase',choices=['acquire','path','refine'],default='acquire');args=parser.parse_args()
    if args.phase=='acquire':acquire(args.spacing,args.extent)
    elif args.phase=='path':make_path(args.spacing,args.extent)
    else:refine_central_path(args.spacing,args.extent,inner_extent=args.inner_extent,outer_spacing=args.outer_spacing)
