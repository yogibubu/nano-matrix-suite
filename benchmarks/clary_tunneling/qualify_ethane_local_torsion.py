"""Local C--C torsion, constrained internal SAM bath and archived ethane PES.

Only existing IRC geometries and existing analytic-fit DVR spectra are used.
Reference derivative stencils on the analytical PES do not enter the five-
Hessian potential fit; no new IRC or angular DVR source samples are added.
"""
import json,socket,time
import numpy as np
import prepare_ethane_native_transfer as prep
from extend_polyatomic_campaign import chemical_chart,load_ethane_surface
from matrix_smith.local_torsion import build_local_torsion_section
from matrix_smith.evaluation import build_gic_b_matrix
from matrix_gf.local_lam import conditional_internal_modes,acquire_conditional_internal_field
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
from matrix_trinity.torsional_bath import constrained_bath_frame,torsional_bath_metric

ROOT=prep.ROOT;DATA=prep.DATA;OUT=ROOT/'docs/reports/ethane_local_torsion_20261026'
B=prep.common.BOHR_TO_ANGSTROM;CM=prep.common.CM_PER_HARTREE


def source_jet(pes,xyz):
    x=np.asarray(xyz,float)
    from qualify_public_pes import gradient,hessian,EH_KCAL
    g=(4*gradient(lambda q:pes(q.reshape(x.shape)),x.ravel(),.001)-gradient(lambda q:pes(q.reshape(x.shape)),x.ravel(),.002))/3/EH_KCAL
    h=(4*hessian(pes,x,.004)-hessian(pes,x,.008))/3/EH_KCAL
    return pes(x)/EH_KCAL,g,h


def frame(row,*,stationary=False):
    xyz=np.array(row['xyz_A']);mass=prep.MASS
    tangent=np.array(row['tangent']);cov=tangent*np.repeat(np.sqrt(mass),3)
    section=build_local_torsion_section(chemical_chart(),xyz,mass,fixed_cartesian_covectors=cov[None])
    folder=OUT/'geometry'/f"node_{row['arc_A_sqrt_amu']:+.2f}";geometry=section.realization(folder)
    x,a,b=geometry(np.zeros(section.definition.rank));arc=float(row['arc_A_sqrt_amu'])
    anchor=prep.FOLDER/f'cartesian_anchor_{arc:+.2f}.npz';cache=OUT/f'cartesian_{arc:+.2f}.npz'
    if anchor.exists():packet=dict(np.load(anchor));e,g,h=packet['energy'],packet['gradient'],packet['hessian']
    elif cache.exists():packet=dict(np.load(cache));e,g,h=packet['energy'],packet['gradient'],packet['hessian']
    else:
        e,g,h=source_jet(load_ethane_surface(),xyz);np.savez_compressed(cache,energy=e,gradient=g,hessian=h)
    active=[i for i in range(section.definition.rank) if i not in section.torsion_indices] if stationary else section.sam_indices
    modes=conditional_internal_modes(g,h,a,b,mass,active)
    realization=modes.realization(geometry)
    bp=np.asarray(build_gic_b_matrix(section.definition,coordinates_angstrom=xyz).rows)[list(section.torsion_indices)]
    leak=float(np.max(abs(bp@modes.cartesian_displacements_angstrom)))
    delta=np.random.default_rng(712).normal(size=len(active))*.015
    finite=float(np.max(abs(section.torsion_displacement(realization(delta)[0]))))
    if leak>1e-10 or finite>1e-9:raise ValueError('local torsion was not held fixed by the SAM realization')
    rotor=section.rotor_velocity(xyz)
    # Existing TRINITY owner: retain full mixed metric for the physical rotor
    # path and the bath normal to the local dihedral, without normal-mode picks.
    rigid=prep.eckart_rigid_constraint_rows(xyz,mass);weights=np.repeat(mass,3)
    rotor-=rigid.T/weights[:,None]@np.linalg.solve(rigid@(rigid.T/weights[:,None]),rigid@rotor)
    bath=constrained_bath_frame(xyz/B,mass,bp[0]*B)
    metric=torsional_bath_metric(bath,rotor/B,mass,bp[0]*B)
    record=dict(arc=arc,central_bonds=section.central_bonds,active_modes=len(active),
        maximum_torsion_derivative=leak,finite_torsion_displacement_radian=finite,
        minimum_frequency_cm=float(modes.frequencies_cm.min()),
        path_inertia_amu_A2=metric.path_inertia_amu_bohr2*B*B,
        normal_inertia_amu_A2=metric.normal_inertia_amu_bohr2*B*B,
        relative_mixed_metric_norm=float(np.linalg.norm(metric.mixed_amu_sqrt_bohr)/np.sqrt(metric.path_inertia_amu_bohr2)))
    return section,modes,realization,record


def field_to_sonic(packet):
    return SonicVPT2Input(*(packet[k] for k in ('hessian','cubic','quartic','G','G1','G2','scalar')),'semidiagonal_model')


def checked_field_cache(target,xyz,modes):
    """Resume only a field bound to this geometry and signed local frame."""
    packet=dict(np.load(target))
    expected=dict(xyz=xyz,vectors=modes.mass_weighted_modes,
        frequencies_cm=modes.frequencies_cm,coordinate_displacements=modes.coordinate_displacements)
    for key,value in expected.items():
        if key not in packet or packet[key].shape!=np.shape(value) or not np.allclose(packet[key],value,rtol=1e-12,atol=1e-12):
            raise ValueError(f'cached conditional field has a different geometry or signed frame: {target}, {key}')
    return packet


def rows():
    path=json.loads((DATA/'path_chemical.json').read_text())
    support=json.loads((ROOT/'docs/reports/native_positive_transverse_response_20261026/H_C2H6/complete_rate_comparison.json').read_text())['source_summary']['occupation_completion']
    arcs={r['arc'] for r in support}
    return [r for r in sorted(path['points'],key=lambda r:abs(r['arc_A_sqrt_amu'])) if r['arc_A_sqrt_amu'] in arcs]


def reactant():
    """The same geometric separation at the archived ethane minimum.

    All potential stencils are conditional SAM displacements. The existing
    periodic torsion fit and DVR spectrum receive no additional samples.
    """
    if socket.gethostname()!='Mac.homenet.telecomitalia.it':raise RuntimeError('verified compute host required')
    from matrix_smith import read_gic_definition_from_xyzin
    OUT.mkdir(parents=True,exist_ok=True)
    preparation=json.loads((DATA/'reference_preparation.json').read_text())
    embedded=np.array(preparation['reactant_embedded_xyz_A']);xyz=embedded[:8];mass=prep.MASS[:8]
    section=build_local_torsion_section(read_gic_definition_from_xyzin(DATA/'reactant.xyzin'),xyz,mass)
    geometry=section.realization(OUT/'geometry/reactant');pes=load_ethane_surface()
    def fragment(x):
        y=embedded.copy();y[:8]=x;return pes(y)
    source=OUT/'cartesian_reactant.npz'
    if source.exists():p=dict(np.load(source));e,g,h=[p[k] for k in ('energy','gradient','hessian')]
    else:
        e,g,h=source_jet(fragment,xyz);np.savez_compressed(source,energy=e,gradient=g,hessian=h)
    _,a,b=geometry(np.zeros(section.definition.rank))
    modes=conditional_internal_modes(g,h,a,b,mass,section.sam_indices)
    realization=modes.realization(geometry);target=OUT/'original_field_reactant.npz'
    if target.exists():packet=checked_field_cache(target,xyz,modes)
    else:
        packet=acquire_conditional_internal_field(lambda x:source_jet(fragment,x),realization,len(modes.frequencies_cm),mass)
        np.savez_compressed(target,**packet,xyz=xyz,vectors=modes.mass_weighted_modes,
            frequencies_cm=modes.frequencies_cm,coordinate_displacements=modes.coordinate_displacements)
    vacuum=anharmonic_zero_point_energy(field_to_sonic(packet))
    hdc=solve_sonic_hdcpt2(field_to_sonic(packet),temperatures_K=(200.,300.,1000.),partition_model='oscillator')
    value,j,_=section.displacement_kernel().value(xyz)
    delta=np.random.default_rng(713).normal(size=len(modes.frequencies_cm))*.015
    report=dict(active_modes=len(modes.frequencies_cm),central_bonds=section.central_bonds,
        maximum_torsion_derivative=float(np.max(abs(j.T@modes.cartesian_displacements_angstrom))),
        finite_torsion_displacement_radian=float(np.max(abs(section.torsion_displacement(realization(delta)[0])))),
        minimum_frequency_cm=float(modes.frequencies_cm.min()),zero_point_cm=vacuum['zero_point_cm'],
        minimum_HDC_fundamental_cm=float(hdc.fundamentals_cm.min()),new_DVR_angles=0,new_IRC_centers=0)
    (OUT/'reactant_qualification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('LOCAL_TORSION_REACTANT',report,flush=True)


def run(fields=False):
    if socket.gethostname()!='Mac.homenet.telecomitalia.it':raise RuntimeError('verified compute host required')
    OUT.mkdir(parents=True,exist_ok=True);pes=load_ethane_surface();report=dict(nodes=[],failed=[],new_IRC_centers=0,new_DVR_angles=0)
    for row in rows():
        arc=row['arc_A_sqrt_amu'];started=time.perf_counter()
        try:
            section,modes,geometry,record=frame(row,stationary=arc==0.)
            if fields:
                target=OUT/f'original_field_{arc:+.2f}.npz'
                if target.exists():packet=checked_field_cache(target,np.array(row['xyz_A']),modes)
                else:
                    packet=acquire_conditional_internal_field(lambda x:source_jet(pes,x),geometry,len(modes.frequencies_cm),prep.MASS)
                    np.savez_compressed(target,**packet,xyz=np.array(row['xyz_A']),vectors=modes.mass_weighted_modes,
                        frequencies_cm=modes.frequencies_cm,coordinate_displacements=modes.coordinate_displacements)
                if arc==0.:
                    from hch4_statistical_fields import intrinsic_restriction
                    compatible=dict(packet)
                    for key in ('hessian','cubic','quartic'):compatible[key]=compatible[key]*CM
                    bound=intrinsic_restriction(compatible,range(1,len(modes.frequencies_cm)))
                else:bound=field_to_sonic(packet)
                vacuum=anharmonic_zero_point_energy(bound);hdc=solve_sonic_hdcpt2(bound,temperatures_K=(200.,300.,1000.),partition_model='oscillator')
                record.update(zero_point_cm=vacuum['zero_point_cm'],harmonic_cm=vacuum['harmonic_cm'],
                    cubic_second_order_cm=vacuum['cubic_second_order_cm'],quartic_kinetic_cm=vacuum['quartic_kinetic_cm'],
                    minimum_HDC_fundamental_cm=float(hdc.fundamentals_cm.min()))
            report['nodes'].append(record);print('LOCAL_TORSION_NODE',arc,record,'seconds',time.perf_counter()-started,flush=True)
        except (ValueError,np.linalg.LinAlgError) as error:
            report['failed'].append(dict(arc=arc,reason=str(error)));print('LOCAL_TORSION_FAILED',arc,str(error),flush=True)
        (OUT/'section_qualification.json').write_text(json.dumps(report,indent=2)+'\n')
    if report['failed']:raise ValueError('local-torsion section did not qualify on all original nodes')


if __name__=='__main__':
    import sys
    if '--reactant' in sys.argv:reactant()
    else:run(fields='--fields' in sys.argv)
