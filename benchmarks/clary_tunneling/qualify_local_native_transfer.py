"""Fixed-budget scalar reconstruction with measured conditional stationary jets."""
import argparse,json,socket,shutil
import numpy as np
import qualify_ethane_local_torsion as local
import recalculate_ethane_local_torsion_rates as kinetic
import prepare_ethane_native_transfer as prep
import qualify_native_transverse_response as response
from matrix_architect.conditional_stationary import complete_conditional_fourjet
from matrix_architect.native_local_field import NativeLocalField
from matrix_architect.native_coordinate_quartic import NativeCoordinateQuartic
from matrix_architect.eckart_invariant_field import EckartInvariantField
from matrix_architect.native_exchange_partition import NativeFieldPartition
from matrix_architect.irc_energy_completion import IRCEnergyCompletion
from matrix_gf.local_lam import acquire_conditional_internal_field,conditional_internal_modes
from matrix_smith.local_torsion import build_local_torsion_section
from matrix_smith import read_gic_definition_from_xyzin
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from hch4_statistical_fields import intrinsic_restriction
from compute_reference_lam_rates import source_path,serial
from freeze_reference_sctst_sct import compute_spectra,complete_statistics
from dataclasses import replace

ROOT=local.ROOT;OUT=ROOT/'docs/reports/local_native_transfer_20261027';B=local.B;CM=local.CM
EXTEND=False
TRANSPORT=False
BLEND=False
RATIONAL=False
GAUSSIAN=False


def scalar_jet(field,xyz):
    p=field(xyz)
    return p.energy_hartree,p.gradient_hartree_per_bohr/B,p.hessian_hartree_per_bohr2/B**2


def rigid_rotor(section):
    xyz=section.reference;mass=section.masses;r=section.rotor_velocity(xyz)
    constraints=prep.eckart_rigid_constraint_rows(xyz,mass);m=np.repeat(mass,3)
    mr=constraints.T/m[:,None]
    return r-mr@np.linalg.solve(constraints@mr,constraints@r)


def stationary(field,section,geometry,target,folder,label):
    """Complete only the source SAM section; keep the full quadratic jet."""
    raw=field.base if isinstance(field,EckartInvariantField) else field
    n=len(target['hessian']);xyz,a,_=geometry(np.zeros(n));rotor=rigid_rotor(section)
    _,j,_=raw.kernel.value(xyz)
    projection=np.linalg.inv(j.T@np.column_stack((a,rotor)))[:n]
    path=folder/(label+'_native_conditional.npz')
    if path.exists():
        saved=np.load(path);quartic=NativeCoordinateQuartic(*[saved[k] for k in ('quadratic','cubic','quartic')])
    else:
        resident=acquire_conditional_internal_field(lambda x:scalar_jet(field,x),geometry,n,section.masses)
        quartic=complete_conditional_fourjet(raw.quartic_model,raw.kernel,geometry,projection,
            resident['cubic'],resident['quartic'],target['cubic'],target['quartic'])
        np.savez_compressed(path,quadratic=quartic.quadratic,cubic=quartic.cubic,quartic=quartic.quartic)
    corrected=NativeLocalField(raw.atoms,raw.kernel,raw.energy,raw.linear,raw.quadratic,quartic)
    invariant=EckartInvariantField(corrected,xyz,section.masses)
    check=folder/(label+'_conditional_check.json')
    if not check.exists():
        actual=acquire_conditional_internal_field(lambda x:scalar_jet(invariant,x),geometry,n,section.masses)
        errors={k:float(np.max(abs(actual[k]-target[k])))*CM for k in ('hessian','cubic','quartic')}
        old=field(xyz);new=invariant(xyz)
        errors.update(full_gradient_change=float(np.max(abs(old.gradient_hartree_per_bohr-new.gradient_hartree_per_bohr))),
            full_Hessian_change=float(np.max(abs(old.hessian_hartree_per_bohr2-new.hessian_hartree_per_bohr2))),
            unobserved_LAM_mixed_terms='resident scalar functional closure; no new LAM source samples')
        kinetic.save(check,errors)
        if max(errors[k] for k in ('hessian','cubic','quartic'))>1.:
            raise ValueError('stationary conditional four-jet mismatch: '+str(errors))
    return invariant


def prepare_ethane():
    folder=OUT/'H_C2H6';folder.mkdir(parents=True,exist_ok=True)
    model,raw,rows,e0,owner,rx=prep.acquire();fields=list(model.base.fields)
    ts_index=next(i for i,f in enumerate(fields) if hasattr(f.base,'quartic_model') and f.base.quartic_model is not None)
    tsrow=next(r for r in local.rows() if r['arc_A_sqrt_amu']==0.)
    section,modes,geometry,_=local.frame(tsrow,stationary=True)
    target=dict(np.load(local.OUT/'original_field_+0.00.npz'))
    fields[ts_index]=stationary(fields[ts_index],section,geometry,target,folder,'TS')
    # The reactant embedding fixes the separated H and retains the fragment's
    # original local reference, geometry and source energy origin.
    rd=read_gic_definition_from_xyzin(prep.DATA/'reactant.xyzin')
    rs=build_local_torsion_section(rd,rx[:8],prep.MASS[:8]);rg=rs.realization(local.OUT/'geometry/reactant')
    source=dict(np.load(local.OUT/'cartesian_reactant.npz'));_,a,b=rg(np.zeros(rd.rank))
    rm=conditional_internal_modes(source['gradient'],source['hessian'],a,b,prep.MASS[:8],rs.sam_indices)
    rfield=fields[0].base.field
    corrected=stationary(EckartInvariantField(rfield,rx[:8],prep.MASS[:8]),rs,rm.realization(rg),
        dict(np.load(local.OUT/'original_field_reactant.npz')),folder,'reactant')
    fields[0]=EckartInvariantField(prep.EmbeddedField(corrected,range(8)),rx,prep.MASS)
    partition=NativeFieldPartition(fields,model.base.positions,model.progress)
    s=[model.base.positions[0]];delta=[0.]
    for row in sorted(rows,key=lambda r:r['arc_A_sqrt_amu']):
        xyz=np.array(row['xyz_A']);position=model.progress.value(xyz)
        s.append(position);delta.append(e0+row['electronic_cm']/CM-partition(xyz).energy_hartree)
    s.append(model.base.positions[-1]);delta.append(0.)
    corrected=IRCEnergyCompletion(partition,model.progress,s,delta,
        protected_orders={float(x):4 if abs(x)<1e-12 else 2 for x in model.base.positions[1:-1]})
    rotor=rigid_rotor(section);m=np.repeat(prep.MASS,3);v=rotor*np.sqrt(m);v/=np.linalg.norm(v)
    raw=dict(raw,vectors=np.column_stack((modes.mass_weighted_modes[:,0],v,modes.mass_weighted_modes[:,1:])),
        frequencies_cm=np.r_[modes.frequencies_cm[0],raw['frequencies_cm'][1],modes.frequencies_cm[1:]])
    prepared=(corrected,raw,rows,e0,owner,rx)
    result=response.build('H_C2H6',prepared=prepared,output_directory=folder,local_lam_kernel=section.displacement_kernel(),
        response_domain='native_channel' if EXTEND else 'calibration',transport_hessian_jets=TRANSPORT,bounded_log_blend=BLEND,rational_response=RATIONAL,gaussian_response=GAUSSIAN)
    return result


def ethane():
    fitted,model,raw,owner,folder,source=prepare_ethane()
    manifest=dict(nodes=[],failed=[],new_source_points=0,source_nodes=16)
    targets=folder/'path_fields';targets.mkdir(exist_ok=True)
    byarc={float(r['arc_A_sqrt_amu']):r for r in local.rows()}
    e0=float(np.load(prep.FOLDER/'cartesian_anchor_+0.00.npz')['energy'])-next(r['electronic_cm'] for r in source if r['arc_A_sqrt_amu']==0.)/CM
    for arc,row in sorted(byarc.items(),key=lambda item:abs(item[0])):
        target=targets/f'node_{arc:+.2f}.npz'
        if not target.exists():
            section,modes,geometry,_=local.frame(row,stationary=arc==0.)
            metric=None
            original=local.OUT/f'original_field_{arc:+.2f}.npz'
            if original.exists():
                try:
                    bound=local.checked_field_cache(original,np.array(row['xyz_A']),modes)
                    metric=tuple(bound[k] for k in ('G','G1','G2','scalar'))
                except ValueError:
                    pass  # A different signed frame requires the metric to be recomputed.
            packet=acquire_conditional_internal_field(lambda x:scalar_jet(fitted,x),geometry,len(modes.frequencies_cm),prep.MASS,metric_jet=metric)
            np.savez_compressed(targets/f'raw_{arc:+.2f}.npz',**packet)
            active=np.arange(len(modes.frequencies_cm))
            if arc==0.:
                active=active[1:];compatible=dict(packet)
                for key in ('hessian','cubic','quartic'):compatible[key]=compatible[key]*CM
                field=intrinsic_restriction(compatible,active)
            else:field=local.field_to_sonic(packet)
            vacuum=anharmonic_zero_point_energy(field)
            hdc=solve_sonic_hdcpt2(field,temperatures_K=tuple(kinetic.T),partition_model='oscillator')
            if np.any(hdc.fundamentals_cm<=0):raise ValueError('nonpositive conditional HDC spectrum at '+str(arc))
            freq,displacement,*_=_modalize_sonic_field(field)
            vectors=np.repeat(np.sqrt(prep.MASS),3)[:,None]*geometry(np.zeros(len(modes.frequencies_cm)))[1][:,active]@displacement
            vectors/=np.linalg.norm(vectors,axis=0)
            np.savez_compressed(target,arc=arc,xyz=np.array(row['xyz_A']),tangent=np.array(row['tangent']),vectors=vectors,
                electronic_cm=(fitted(np.array(row['xyz_A'])).energy_hartree-e0)*CM,
                zero_point_cm=vacuum['zero_point_cm'],frequencies_cm=freq,
                fundamentals_cm=hdc.fundamentals_cm,x_matrix_cm=hdc.x_matrix_cm)
        manifest['nodes'].append(dict(arc=arc,file=str(target.relative_to(ROOT))))
        kinetic.save(targets/'fields.json',manifest);print('LOCAL_NATIVE_FIELD',arc,flush=True)
    d,domain,summary=kinetic.inputs()
    source_rate=np.array(json.loads((kinetic.OUT/'rates.json').read_text())['raw_rates'])[3]
    path,values,description=source_path('H_C2H6',d['states'],fields_directory=targets)
    lam0=d['extra_spectral_sectors'][0]['ground_included_in_source_cm']
    d.update(path=replace(path,adiabatic_potential_cm=path.adiabatic_potential_cm+lam0),values=values+lam0,
        output_directory=folder)
    e,prob,diagnostics=compute_spectra(d,only_hybrid=True)
    actual=complete_statistics(d,e,prob,save_spectra=False)
    error=actual['rates'][0]/source_rate-1
    output=dict(case='H_C2H6',temperatures_K=d['T'],original_PES_rates=source_rate,
        fitted_rates=actual['rates'][0],relative_errors=error,qualified_30_percent=bool(np.all(abs(error)<=.30)),
        shared_local_TS_core_reactant_WL_DVR_rotation=True,source_nodes=16,new_source_points=0,
        criterion_fraction=.30,statistics=actual,diagnostics=diagnostics,occupation_domain=domain,
        reference='same complete model on the original analytic PES; not experiment')
    kinetic.save(folder/'complete_rate_comparison.json',output)
    print('LOCAL_NATIVE_COMPARISON',serial(output),flush=True)


def ammonia():
    import qualify_oh_ch4_local_native_rates as comparison
    folder=OUT/'H_NH3';folder.mkdir(parents=True,exist_ok=True)
    fitted,_,raw,owner,_,_=response.build('H_NH3',output_directory=folder,
        response_domain='native_channel' if EXTEND else 'calibration',transport_hessian_jets=TRANSPORT,bounded_log_blend=BLEND,rational_response=RATIONAL,gaussian_response=GAUSSIAN)
    response.configure('H_NH3',owner,folder)
    report=comparison.acquire_fields(fitted,raw)
    if report['failed']:raise ValueError('all original ammonia nodes must remain')
    comparison.rates()


if __name__=='__main__':
    if socket.gethostname()!='Mac.homenet.telecomitalia.it':raise RuntimeError('verified compute host required')
    parser=argparse.ArgumentParser();parser.add_argument('case',choices=['H_C2H6','H_NH3'])
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--extend-response',action='store_true')
    modes.add_argument('--transport-hessian-jets',action='store_true')
    modes.add_argument('--bounded-log-blend',action='store_true')
    modes.add_argument('--rational-response',action='store_true')
    modes.add_argument('--gaussian-response',action='store_true');args=parser.parse_args();case=args.case
    if args.extend_response or args.transport_hessian_jets or args.bounded_log_blend or args.rational_response or args.gaussian_response:
        previous=OUT/case;GAUSSIAN=args.gaussian_response;RATIONAL=args.rational_response;BLEND=args.bounded_log_blend;TRANSPORT=args.transport_hessian_jets or BLEND or RATIONAL or GAUSSIAN
        OUT=ROOT/('docs/reports/local_native_gaussian_20261027' if GAUSSIAN else 'docs/reports/local_native_rational_20261027' if RATIONAL else 'docs/reports/local_native_bounded_blend_20261027' if BLEND else 'docs/reports/local_native_jet_transport_20261027' if TRANSPORT else 'docs/reports/local_native_transfer_extended_20261027');EXTEND=True
        (OUT/case).mkdir(parents=True,exist_ok=True)
        for pattern in ('*_native_conditional.npz','*_conditional_check.json'):
            for p in previous.glob(pattern):shutil.copy2(p,OUT/case/p.name)
    {'H_C2H6':ethane,'H_NH3':ammonia}[case]()
