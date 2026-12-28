"""Prepare fixed-budget ethane native fields on an existing analytical PES.

Five off-TS Hessian centers are unchanged. Existing SAM quartics and DVR
spectra are reused; the missing product-fragment quartic is acquired once
at its already archived stationary geometry, without new IRC/DVR points.
"""
import json,socket
import numpy as np
from types import SimpleNamespace
import fit_oh_ch4_local_native_partition as common
from qualify_public_pes import Surface,gradient,hessian,EH_KCAL
from start_molecular_rates import modes
from qualify_pas_hch4 import Provider,acquire_tiered_anharmonic
from matrix_smith import read_gic_definition_from_xyzin,write_sonic_build_sections_from_cartesian
from matrix_smith.eckart_chart import eckart_rigid_constraint_rows
from matrix_smith.eckart_alignment import EckartAlignment
from matrix_smith.native_displacement import NativeInternalDisplacement
from matrix_architect.native_local_field import NativeLocalField
from matrix_architect.native_coordinate_quartic import NativeCoordinateQuartic
from matrix_architect.native_exchange_partition import NativeFieldPartition
from matrix_architect.irc_energy_completion import IRCEnergyCompletion
from matrix_architect.eckart_invariant_field import EckartInvariantField,EckartInvariantProgress
from matrix_architect.native_pic_field import NativePicPoint

ROOT=common.ROOT;SOURCE=common.SOURCE;CASE='H_C2H6';DATA=SOURCE/CASE
FOLDER=ROOT/'docs/reports/ethane_native_transfer_20261026'
MASS=np.array([12.,12.]+[1.00782503223]*7);ATOMS=['C','C']+['H']*7


class EmbeddedField:
    def __init__(self,field,indices):self.field=field;self.indices=np.array(indices);self.atoms=tuple(ATOMS)
    def __call__(self,xyz):
        p=self.field(xyz[self.indices]);g=np.zeros(xyz.size);h=np.zeros((xyz.size,xyz.size))
        index=np.array([3*i+j for i in self.indices for j in range(3)])
        g[index]=p.gradient_hartree_per_bohr;h[np.ix_(index,index)]=p.hessian_hartree_per_bohr2
        return NativePicPoint(p.energy_hartree,g,h)


class FragmentSum:
    atoms=tuple(ATOMS)
    def __init__(self,fields):self.fields=tuple(fields)
    def __call__(self,xyz):
        p=[f(xyz) for f in self.fields]
        return NativePicPoint(sum(x.energy_hartree for x in p),sum(x.gradient_hartree_per_bohr for x in p),sum(x.hessian_hartree_per_bohr2 for x in p))


def lift(raw,frequency,active):
    n=len(frequency);active=np.asarray(active,int)
    tensors=[np.zeros((n,)*k) for k in (2,3,4)]
    for tensor,name in zip(tensors,('hessian','cubic','quartic')):
        tensor[np.ix_(*([active]*tensor.ndim))]=raw[name]
    missing=sorted(set(range(n))-set(active))
    for i in missing:tensors[0][i,i]=frequency[i]
    return tensors


def native_stationary(xyz,mass,atoms,frequency,vectors,tensors,definition,name,energy):
    kernel=NativeInternalDisplacement(definition,xyz)
    l=vectors/np.repeat(np.sqrt(mass),3)[:,None]*np.sqrt(common.KANG/abs(frequency))[None,:]
    geometry=common.chart_map(definition,xyz,mass,l,FOLDER/(name+'_geometry'))
    target=FOLDER/(name+'_native_fourjet.npz')
    if target.exists():
        d=np.load(target);q=NativeCoordinateQuartic(d['quadratic'],d['cubic'],d['quartic'])
    else:
        q=NativeCoordinateQuartic.from_geometry_realization(*[t/common.CM_PER_HARTREE for t in tensors],kernel,geometry)
        np.savez_compressed(target,quadratic=q.quadratic,cubic=q.cubic,quartic=q.quartic)
    return NativeLocalField(atoms,kernel,energy,np.zeros(len(frequency)),q.quadratic,q)


def acquire(*, anchor_positions=(-.5,-.15,-.05,0.,.15,.5), acquired_packets=None):
    FOLDER.mkdir(parents=True,exist_ok=True)
    from extend_polyatomic_campaign import load_ethane_surface,chemical_chart
    # Compile the unchanged original source if this host lacks its wrapper.
    try:pes=load_ethane_surface()
    except FileNotFoundError:pes=Surface('C2H6H-rev2019')
    prep=json.loads((DATA/'reference_preparation.json').read_text())
    original=json.loads((ROOT/'docs/reports/clary_applications_20261024/public_pes_stationary_checks.json').read_text())['models'][CASE]
    rx=np.array(prep['reactant_embedded_xyz_A']);px=np.array(original['finite_separation_fragment_checks'][1]['xyz_A'])
    path=json.loads((DATA/'path_chemical.json').read_text());points=path['points']+path['unqualified_outer_fields']
    source=dict(points=path['points'],rejected_fields=path['unqualified_outer_fields'])
    tsxyz=np.array(prep['TS_xyz_A']);definition=chemical_chart();anchors=[]
    for arc in anchor_positions:
        target=FOLDER/f'cartesian_anchor_{arc:+.2f}.npz'
        if target.exists():packet=dict(np.load(target))
        elif acquired_packets is not None:
            if arc not in acquired_packets:raise ValueError('missing pre-acquired Hessian; no source extension')
            packet=dict(np.load(acquired_packets[arc]));packet.update(arc=arc,xyz=np.array(next(p['xyz_A'] for p in points if p['arc_A_sqrt_amu']==arc)))
            np.savez_compressed(target,**packet)
        else:
            xyz=tsxyz if arc==0 else np.array(next(p['xyz_A'] for p in points if p['arc_A_sqrt_amu']==arc))
            f=lambda x:pes(np.asarray(x).reshape(xyz.shape))
            g=(4*gradient(f,xyz.ravel(),.001)-gradient(f,xyz.ravel(),.002))/3/EH_KCAL
            h=(4*hessian(pes,xyz,.004)-hessian(pes,xyz,.008))/3/EH_KCAL
            packet=dict(arc=arc,xyz=xyz,energy=pes(xyz)/EH_KCAL,gradient=g,hessian=h)
            np.savez_compressed(target,**packet)
            print('ETHANE_FIXED_HESSIAN',arc,flush=True)
        anchors.append(packet)
    harmonic=FOLDER/'stationary_modes.npz'
    if harmonic.exists():d=dict(np.load(harmonic));tf,tv,rf,rv=[d[k] for k in ('tf','tv','rf','rv')]
    else:
        tf,tv=modes(pes,tsxyz,MASS)
        def fragment(x):
            y=rx.copy();y[:8]=x;return pes(y)
        rf,rv=modes(fragment,rx[:8],MASS[:8]);np.savez_compressed(harmonic,tf=tf,tv=tv,rf=rf,rv=rv)
    # The TS IRC packet archives the original signed/permuted eigenvectors.
    # Frequencies alone cannot recover their phase or degenerate-mode gauge.
    recorded=next(row for row in points if row['arc_A_sqrt_amu']==0.)
    archived_vectors=np.column_stack((recorded['tangent'],recorded['vectors']))
    if np.max(abs(tv-archived_vectors))>1e-12:
        cache=FOLDER/'TS_native_fourjet.npz'
        if cache.exists():
            old=FOLDER/'TS_native_recovered_frame.npz'
            if old.exists():raise ValueError('TS gauge archive already exists; inspect before replacing')
            cache.rename(old)
    tf=np.array(prep['TS_frequencies_cm']);tv=archived_vectors
    np.savez_compressed(harmonic,tf=tf,tv=tv,rf=rf,rv=rv)
    tsraw=dict(np.load(DATA/'TS_SAM_reference.npz'));tensors=lift(tsraw,tf,tsraw['active_modes'])
    ts=native_stationary(tsxyz,MASS,ATOMS,tf,tv,tensors,definition,'TS',pes(tsxyz)/EH_KCAL)
    rraw=dict(np.load(DATA/'reactant_SAM_field.npz'))
    # The historical minimum archive lacks its original signed eigenvectors.
    # Bind the missing endpoint four-jet once to an explicit recoverable gauge;
    # keep the old source and all original kinetic statistics unchanged.
    recovered=FOLDER/'reactant_gauge_bound_quartic.npz'
    rd=read_gic_definition_from_xyzin(DATA/'reactant.xyzin')
    if recovered.exists():
        rraw=dict(np.load(recovered));rf=rraw['source_frequencies_cm'];rv=rraw['vectors']
    else:
        active=rraw['active_modes']
        def fragment(q):
            y=rx.copy();y[:8]=q;return pes(y)
        provider=Provider(fragment,rx[:8],rf,rv,'internal',rd,masses=MASS[:8])
        def embed(q):
            full=np.zeros(len(rf));full[active]=q;return full
        scans=[acquire_tiered_anharmonic(lambda q:provider.energy(embed(q)),
            lambda q:provider.gradient(embed(q))[active],
            lambda q:provider.hessian(embed(q))[np.ix_(active,active)],np.zeros(len(active)),
            reaction_mode=0,primary_modes=range(1,len(active)),steps=h) for h in (.04,.06)]
        c,q=[np.nan_to_num((.06**2*scans[0][k]-.04**2*scans[1][k])/(.06**2-.04**2))
            for k in ('cubic','quartic')]
        rraw=dict(hessian=scans[0]['reference_hessian'],cubic=c,quartic=q,
            active_modes=active,source_frequencies_cm=rf,vectors=rv,xyz=rx[:8])
        np.savez_compressed(recovered,**rraw);print('ETHANE_REACTANT_GAUGE_BOUND_QUARTIC_READY',flush=True)
    rtensors=lift(rraw,rf,rraw['active_modes'])
    reactant=native_stationary(rx[:8],MASS[:8],ATOMS[:8],rf,rv,rtensors,
        rd,'reactant_gauge_bound',pes(rx)/EH_KCAL)
    # The archived product already separates the H2 and ethyl fragments.
    hydrogen=[i for i,a in enumerate(ATOMS) if a=='H']
    hh=min(((i,j) for i in hydrogen for j in hydrogen if i<j),key=lambda pair:np.linalg.norm(px[pair[0]]-px[pair[1]]))
    direction=px[hh[0]]-px[hh[1]];direction/=np.linalg.norm(direction)
    center=(px[hh[0]]+px[hh[1]])/2
    px[hh[0]]=center+.5*.74241*direction;px[hh[1]]=center-.5*.74241*direction
    ethyl=[i for i in range(9) if i not in hh];x=px[ethyl]
    sourcexyz=FOLDER/'ethyl.xyz';sourcexyz.write_text('7\nArchived product fragment\n'+'\n'.join(ATOMS[i]+' '+' '.join(map(str,px[i])) for i in ethyl)+'\n')
    product_definition_file=FOLDER/'ethyl.xyzin'
    if product_definition_file.exists():pd=read_gic_definition_from_xyzin(product_definition_file)
    else:pd=write_sonic_build_sections_from_cartesian(sourcexyz,product_definition_file,symmetry_group='Cs')
    def fragment(q):
        y=px.copy();y[ethyl]=q;return pes(y)
    product=FOLDER/'ethyl_quartic.npz'
    if product.exists():p=dict(np.load(product));pf,pv=p['frequencies_cm'],p['vectors']
    else:
        pf,pv=modes(fragment,x,MASS[ethyl]);provider=Provider(fragment,x,pf,pv,'internal',pd,masses=MASS[ethyl])
        scans=[acquire_tiered_anharmonic(provider.energy,provider.gradient,provider.hessian,np.zeros(len(pf)),
            reaction_mode=0,primary_modes=range(1,len(pf)),steps=h) for h in (.04,.06)]
        c,q=[np.nan_to_num((.06**2*scans[0][k]-.04**2*scans[1][k])/(.06**2-.04**2)) for k in ('cubic','quartic')]
        p=dict(hessian=scans[0]['reference_hessian'],cubic=c,quartic=q,frequencies_cm=pf,vectors=pv)
        np.savez_compressed(product,**p);print('ETHANE_PRODUCT_QUARTIC_READY',flush=True)
    product_field=native_stationary(x,MASS[ethyl],[ATOMS[i] for i in ethyl],pf,pv,[p[k] for k in ('hessian','cubic','quartic')],pd,'ethyl',pes(px)/EH_KCAL)
    # H2 is already a native stretching function in the published potential.
    # Its stretching four-jet comes from the published Morse constants; the
    # product energy origin is carried once by the ethyl field.
    from qualify_nh3_native_scalar_rates import BondDisplacement
    reference=px[list(hh)];r0=np.linalg.norm(reference[0]-reference[1]);kernel=BondDisplacement(reference)
    # Published PES constants: r0hh=0.74241 A, D=109.858 kcal/mol, alpha=1.95570/A.
    # Native quartic composition preserves the molecular stretching four-jet.
    from matrix_architect.native_variable_quartic import NativeVariableQuartic
    depth=109.858/EH_KCAL;alpha=1.95570
    q=NativeVariableQuartic([r0],[[2*depth*alpha**2]],[[[-6*depth*alpha**3]]],
        [[[[14*depth*alpha**4]]]],radial_indices=[0])
    polynomial=NativeCoordinateQuartic(*q.tensors[1:])
    h2=NativeLocalField([ATOMS[i] for i in hh],kernel,0.,[0.],polynomial.quadratic,polynomial)
    fragments=FragmentSum([EmbeddedField(product_field,ethyl),EmbeddedField(h2,hh)])
    fields=[];geometries=[]
    for packet in anchors:
        xyz=packet['xyz']
        if packet['arc']==0.:field=ts
        else:field=NativeLocalField.from_cartesian_jet(ATOMS,NativeInternalDisplacement(definition,xyz),xyz,
            packet['energy'],packet['gradient'],packet['hessian'],rigid_constraint_rows=eckart_rigid_constraint_rows(xyz,MASS))
        fields.append(field);geometries.append(xyz)
    geometries=[rx,*geometries,px];fields=[EmbeddedField(reactant,range(8)),*fields,fragments]
    alignment=EckartAlignment(tsxyz,MASS);aligned=json.loads(json.dumps(source));roots=np.repeat(np.sqrt(MASS),3)
    for row in aligned['points']+aligned['rejected_fields']:
        y,a,_=alignment.differential(np.array(row['xyz_A']));row['xyz_A']=y.tolist()
        row['tangent']=(roots*(a@(np.array(row['tangent'])/roots))).tolist()
    progress=EckartInvariantProgress(common.internal_progress(definition,aligned,
        [alignment.value(x) for x in geometries],masses=MASS,project_rigid=True),tsxyz,MASS)
    fields=[EckartInvariantField(f,x,MASS) for f,x in zip(fields,geometries)]
    positions=np.array([progress.value(x) for x in geometries]);base=NativeFieldPartition(fields,positions,progress)
    e0=pes(rx)/EH_KCAL;s=[positions[0]];delta=[0.];retained=[]
    for row in sorted(points,key=lambda r:r['arc_A_sqrt_amu']):
        xyz=np.array(row['xyz_A']);position=progress.value(xyz)
        if not positions[0]<position<positions[-1]:continue
        s.append(position);delta.append(e0+row['electronic_cm']/common.CM_PER_HARTREE-base(xyz).energy_hartree);retained.append(row)
    s.append(positions[-1]);delta.append(0.)
    model=IRCEnergyCompletion(base,progress,s,delta,protected_orders={float(s):4 if abs(s)<1e-12 else 2 for s in positions[1:-1]})
    raw=dict(xyz=tsxyz,vectors=tv,frequencies_cm=tf)
    owner=SimpleNamespace(MASS=MASS,FOLDER=FOLDER,TS_LAM_count=1)
    return model,raw,retained,e0,owner,rx


if __name__=='__main__':
    if socket.gethostname()!='Mac.homenet.telecomitalia.it':raise RuntimeError('verified compute host required')
    acquire();print('ETHANE_NATIVE_PREPARED',flush=True)
