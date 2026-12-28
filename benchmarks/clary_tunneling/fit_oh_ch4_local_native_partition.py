"""Fixed-budget scalar native fields: minima, TS four-jet and five IRC Hessians."""
from pathlib import Path
import sys,json,socket
import numpy as np
from itertools import permutations
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
from matrix_architect.native_exchange_partition import NativeFieldPartition
from matrix_architect.internal_path_progress import InternalPathProgress
from matrix_architect.native_coordinate_quartic import NativeCoordinateQuartic
from matrix_architect.native_local_field import NativeLocalField
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_architect.reaction_path_hessian_fit import transverse_kernel_spectrum
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith.reaction_path import bond_change_analysis_definition
from matrix_smith.frozen_gic_realization import frozen_gic_realization as chart_map
from matrix_smith.native_displacement import NativeInternalDisplacement
from matrix_smith.definition_io import _symmetry_operations
from matrix_core import read_sectioned_lines
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM,CM_PER_HARTREE
BASE=ROOT/'docs/reports/reference_sctst_sct_lam_20261025'
SOURCE=ROOT/'docs/reports/clary_applications_20261024/extended_polyatomic_campaign_20261025'
OUT=ROOT/'docs/reports/oh_ch4_valence_calibration_20261026'
CASE='OH_CH4'
EH_KCAL=627.5094740631
MASS=np.array([1.00782503223,12.,1.00782503223,1.00782503223,1.00782503223,15.99491461957,1.00782503223])
KANG=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE*BOHR_TO_ANGSTROM**2

FOLDER=OUT/'local_native_partition_smith'


def internal_progress(definition,path,geometries,*,masses=None,project_rigid=False):
    mass=MASS if masses is None else np.asarray(masses,float)
    from matrix_smith.evaluation import evaluate_gic_values,build_gic_b_matrix
    from matrix_smith.second_derivatives import analytic_primitive_hessian
    from matrix_zaff.primitive_second_derivative import analytic_primitive_second_derivative
    points=sorted(path['points']+path['rejected_fields'],key=lambda r:r['arc_A_sqrt_amu'])
    # The available IRC supplies geometry only; it adds no Hessian anchors.
    s=[float(r['arc_A_sqrt_amu']) for r in points]
    xyz=[np.asarray(r['xyz_A']) for r in points]
    vectors=[np.asarray(r['tangent'])/np.repeat(np.sqrt(mass),3) for r in points]
    for endpoint,at_start in ((geometries[0],True),(geometries[-1],False)):
        index=0 if at_start else -1;delta=endpoint-xyz[index]
        distance=float(np.linalg.norm(np.repeat(np.sqrt(mass),3)*delta.ravel()))
        tangent=delta.ravel()/distance*(-1 if at_start else 1)
        if at_start:
            s.insert(0,s[0]-distance);xyz.insert(0,endpoint);vectors.insert(0,tangent)
        else:
            s.append(s[-1]+distance);xyz.append(endpoint);vectors.append(tangent)
    q=[];v=[];normals=[]
    for x,velocity in zip(xyz,vectors):
        b=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=x).rows)
        tangent=b@velocity
        if project_rigid:
            from matrix_smith.eckart_chart import eckart_projected_b_matrix,eckart_rigid_constraint_rows
            b=eckart_projected_b_matrix(b,mass,eckart_rigid_constraint_rows(x,mass))
        metric=(b/np.repeat(mass,3)[None,:])@b.T
        q.append(evaluate_gic_values(definition,coordinates_angstrom=x));v.append(tangent)
        normal=np.linalg.pinv(metric,rcond=1e-12)@tangent
        if np.linalg.norm(metric@normal-tangent)>1e-8*max(1.,np.linalg.norm(tangent)):
            raise ValueError('IRC tangent is not represented by the internal geometry metric')
        normals.append(normal)
    identifiers={p.identifier:i for i,p in enumerate(definition.primitives)}
    combinations=np.zeros((len(definition.gics),len(identifiers)))
    for i,g in enumerate(definition.gics):
        for key,value in g.coefficients:combinations[i,identifiers[key]]=value
    def coordinate_jet(x):
        primitive=[]
        for p in definition.primitives:
            if p.function in ('SOOP','SYCART'):h=analytic_primitive_hessian(p,x)
            else:
                h=np.zeros((x.size,x.size))
                for i,j,value in analytic_primitive_second_derivative(p,x,reference_coordinates=definition.reference_coordinates_angstrom).entries:h[i,j]+=value
            primitive.append(h)
        return (evaluate_gic_values(definition,coordinates_angstrom=x),
            np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=x).rows)*BOHR_TO_ANGSTROM,
            np.einsum('ap,pij->aij',combinations,primitive)*BOHR_TO_ANGSTROM**2)
    return InternalPathProgress(s,q,v,normals,coordinate_jet,
        coordinate_values=lambda x:evaluate_gic_values(definition,coordinates_angstrom=x))


def recover_fixed_anchor_jets(raw,refs):
    """Recover complete E/G/H at the SAME five prescribed Hessian centers.

    The source provides analytic gradients. One fixed central gradient stencil
    recovers each complete Cartesian Hessian. These are the existing Hessian
    acquisitions, not additional IRC or DVR anchor geometries.
    """
    from qualify_alternative_reactions import PublicSurface
    pes=PublicSurface(CASE);recovery=FOLDER/'anchor_recovery.json'
    source_rows=json.loads(recovery.read_text())['rows'] if recovery.exists() else []
    packets=[]
    for ref in refs:
        arc=ref['arc'];xyz=ref['xyz'];target=FOLDER/f'cartesian_anchor_{arc:+.2f}.npz'
        if target.exists():
            packets.append(dict(np.load(target)));continue
        calls=0
        def jet(x):
            nonlocal calls
            import ctypes
            point=np.asfortranarray(x);p=np.empty(1,order='F');g=np.empty((1,7,3),order='F');d=np.empty((1,1,7,3),order='F');flag=ctypes.c_int(1)
            pes.function(point,ctypes.byref(flag),p,g,d);calls+=1
            return float(p[0]/27.211386),g[0].reshape(-1)/51.422067/BOHR_TO_ANGSTROM
        e,g=jet(xyz);step=1e-4;h=np.zeros((21,21))
        for i,delta in enumerate(np.eye(21)*step):h[:,i]=(jet(xyz+delta.reshape(7,3))[1]-jet(xyz-delta.reshape(7,3))[1])/(2*step)
        asymmetry=float(np.max(abs(h-h.T)));h=(h+h.T)/2
        record=dict(xyz=xyz,energy=e,gradient=g,hessian=h,arc=arc)
        np.savez_compressed(target,**record);packets.append(record)
        source_rows.append(dict(arc=arc,analytic_gradient_calls=calls,Hessian_gradient_step_angstrom=step,
            Cartesian_Hessian_antisymmetry_hartree_per_angstrom2=asymmetry))
        print('FIXED_ANCHOR_RECOVERED',source_rows[-1],flush=True)
    (FOLDER/'anchor_recovery.json').write_text(json.dumps(dict(rows=source_rows,extra_IRC_or_DVR_centers=0,
        source_sha256=pes.hash,scope='complete Cartesian jets at the existing TS and five Hessian centers'),indent=2)+'\n')
    return packets


def prepare():
    FOLDER.mkdir(parents=True,exist_ok=True)
    # Resume the completed acquisitions when changing only the progress law.
    import shutil
    previous=OUT/'local_native_partition'
    for old in [*previous.glob('cartesian_anchor_*.npz'),previous/'TS_native_fourjet.npz',previous/'anchor_recovery.json']:
        if old.exists() and not (FOLDER/old.name).exists():shutil.copy2(old,FOLDER/old.name)
    parents=[load_native_pic_field(OUT/role/'selected-native.json') for role in ('reactant','product')]
    atlas=load_native_pic_field(OUT/'exchange_exact/amplitude-reference-native.json')
    raw=dict(np.load(BASE/CASE/'owner_aligned_fields/TS_field.npz'))
    path=json.loads((SOURCE/CASE/'path.json').read_text())
    definition_path=SOURCE/CASE/'TS.xyzin'
    definition=read_gic_definition_from_xyzin(definition_path)
    definition=bond_change_analysis_definition(definition,atom_symbols=['H','C','H','H','H','O','H'],symmetry_operations=_symmetry_operations(read_sectioned_lines(definition_path)))
    l=raw['vectors']/np.repeat(np.sqrt(MASS),3)[:,None]*np.sqrt(KANG/abs(raw['frequencies_cm']))[None,:]
    refs=[dict(arc=0.,xyz=raw['xyz'],point=chart_map(definition,raw['xyz'],MASS,l,FOLDER/'TS_geometry'))]
    for arc in (-.5,-.15,-.05,.15,.5):
        row=next(r for r in path['points']+path['rejected_fields'] if float(r['arc_A_sqrt_amu'])==arc)
        refs.append(dict(arc=arc,xyz=np.asarray(row['xyz_A'])))
    packets=recover_fixed_anchor_jets(raw,refs);local=[];nodes=[];audits=[]
    for packet in packets:
        xyz=packet['xyz'];kernel=NativeInternalDisplacement(definition,xyz)
        field=NativeLocalField.from_cartesian_jet(atlas.atoms,kernel,xyz,float(packet['energy']),packet['gradient'],packet['hessian'])
        p=field(xyz);audits.append(dict(arc=float(packet['arc']),
            gradient_residual=float(max(abs(p.gradient_hartree_per_bohr/BOHR_TO_ANGSTROM-packet['gradient']))),
            Hessian_residual=float(np.max(abs(p.hessian_hartree_per_bohr2/BOHR_TO_ANGSTROM**2-packet['hessian'])))))
        local.append(field);nodes.append(xyz)
    # Preserve the available complete TS quartic by exact stationary composition
    # into the SAME native functions used by the local fields.
    tsidx=next(i for i,p in enumerate(packets) if float(p['arc'])==0.)
    ts=local[tsidx];ref=refs[0];tscache=FOLDER/'TS_native_smith_fourjet.npz'
    if tscache.exists():
        d=np.load(tscache);model=NativeCoordinateQuartic(d['quadratic'],d['cubic'],d['quartic'])
    else:
        def coordinate_second(q):
            xyz,A,B=ref['point'](q);u,g,h=ts.kernel.value(xyz)
            first=(A.T@g).T
            second=(np.einsum('ia,ijt,jb->abt',A,h,A,optimize=True)+np.einsum('it,iab->abt',g,B)).transpose(2,0,1)
            return first,second
        first,second=coordinate_second(np.zeros(15));thirds=[]
        for step in (.02,.01):
            third=np.zeros((15,15,15,15))
            for k,delta in enumerate(np.eye(15)*step):third[:,:,:,k]=(coordinate_second(delta)[1]-coordinate_second(-delta)[1])/(2*step)
            third=sum(third.transpose((0,)+tuple(i+1 for i in p)) for p in permutations(range(3)))/6
            thirds.append(third)
        third=(4*thirds[1]-thirds[0])/3
        model=NativeCoordinateQuartic.from_stationary_jet(raw['hessian']/CM_PER_HARTREE,raw['cubic']/CM_PER_HARTREE,
            raw['quartic']/CM_PER_HARTREE,first,second,third)
        np.savez_compressed(tscache,quadratic=model.quadratic,cubic=model.cubic,quartic=model.quartic)
    source_refs=json.loads((SOURCE/CASE/'references.json').read_text())
    ts.energy=source_refs['reactant_energy_kcal']/EH_KCAL+source_refs['classical_forward_barrier_kcal']/EH_KCAL
    ts.quartic_model=model
    # Native minimum fields supply the separated-channel limits.
    reactant_xyz=np.array(source_refs['reactant_embedded_xyz_A'])
    product_xyz=np.array(json.loads((OUT/'product_geometry_checkpoint.json').read_text())['xyz_angstrom'])
    fields=[parents[0],*local,parents[1]];geometries=[reactant_xyz,*nodes,product_xyz]
    progress=internal_progress(definition,path,geometries)
    positions=np.array([progress.value(x) for x in geometries]);order=np.argsort(positions)
    partition=NativeFieldPartition([fields[i] for i in order],positions[order],progress)
    (FOLDER/'local_jet_checks.json').write_text(json.dumps(audits,indent=2)+'\n')
    return partition,raw


def validate(model,raw):
    definition_path=SOURCE/CASE/'TS.xyzin';definition=read_gic_definition_from_xyzin(definition_path)
    definition=bond_change_analysis_definition(definition,atom_symbols=['H','C','H','H','H','O','H'],symmetry_operations=_symmetry_operations(read_sectioned_lines(definition_path)))
    path=json.loads((SOURCE/CASE/'path.json').read_text());answers=[]
    ref=json.loads((SOURCE/CASE/'references.json').read_text());e0=ref['reactant_energy_kcal']/EH_KCAL
    for arc in (-.5,-.3,-.15,-.05,-.01,0.,.01,.05,.15,.3,.5):
        row=dict(np.load(BASE/CASE/'owner_aligned_fields'/f'node_{arc:+.9f}.npz'))
        if arc==0.:v=raw['vectors'][:,2:];w=raw['frequencies_cm'][2:]
        else:
            source=next(r for r in path['points']+path['rejected_fields'] if float(r['arc_A_sqrt_amu'])==arc)
            v=np.asarray(source['vectors'])[:,1:];w=np.asarray(source['frequencies_cm'])[1:]
        l=v/np.repeat(np.sqrt(MASS),3)[:,None]*np.sqrt(KANG/w)[None,:]
        point=chart_map(definition,row['xyz'],MASS,l,FOLDER/f'validation_geometry_{arc:+.2f}')
        xyz,A,B=point(np.zeros(13));p=model(xyz);g=p.gradient_hartree_per_bohr/BOHR_TO_ANGSTROM
        h=A.T@p.hessian_hartree_per_bohr2@A/BOHR_TO_ANGSTROM**2+np.einsum('i,iab->ab',g,B)
        predicted=(h+h.T)/2*CM_PER_HARTREE
        frequencies,minimum=transverse_kernel_spectrum(predicted,w);reference,_=transverse_kernel_spectrum(row['hessian']*CM_PER_HARTREE,w)
        item=dict(arc=arc,transverse_stable=frequencies is not None,
            energy_error_cm=float((p.energy_hartree-e0)*CM_PER_HARTREE-float(row['electronic_cm'])),
            gradient_max_cm=float(max(abs(A.T@g))*CM_PER_HARTREE),minimum_squared_frequency_cm2=minimum,
            harmonic_ZPE_error_cm=float(.5*sum(frequencies-reference)) if frequencies is not None else None,
            maximum_frequency_error_cm=float(max(abs(frequencies-reference))) if frequencies is not None else None)
        answers.append(item);print('LOCAL_NATIVE_VALIDATION',item,flush=True)
        (FOLDER/'harmonic_validation.json').write_text(json.dumps(dict(rows=answers,global_scalar_PES=True,
            fit_extra_Hessian_centers=0,rate_error_target_fraction=.30,individual_frequency_errors_diagnostic_only=True,
            rate_qualification_completed=False),indent=2)+'\n')
    return answers


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):raise RuntimeError('verified compute host required')
    model,raw=prepare()
    validate(model,raw)
