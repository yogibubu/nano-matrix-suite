"""Second-system test of the unchanged native scalar partition protocol."""
from pathlib import Path
import json,socket,ctypes
import numpy as np
from fit_oh_ch4_local_native_partition import (
    ROOT,BASE,SOURCE,KANG,CM_PER_HARTREE,BOHR_TO_ANGSTROM,EH_KCAL,
    internal_progress,chart_map,read_gic_definition_from_xyzin,
    bond_change_analysis_definition,_symmetry_operations,read_sectioned_lines)
from matrix_architect.native_local_field import NativeLocalField
from matrix_architect.native_coordinate_quartic import NativeCoordinateQuartic
from matrix_architect.native_exchange_partition import NativeFieldPartition
from matrix_architect.native_pic_field import NativePicPoint
from matrix_smith.native_displacement import NativeInternalDisplacement
from qualify_alternative_reactions import PublicSurface,SPECS
import qualify_oh_ch4_local_native_rates as comparison

CASE='H_NH3';SPEC=SPECS[CASE];MASS=np.asarray(SPEC['masses']);ATOMS=SPEC['atoms']
FOLDER=ROOT/'docs/reports/nh3_native_scalar_qualification_20261026'


class BondDisplacement:
    """Inverse-distance native coordinate for a linear diatomic fragment."""
    def __init__(self,reference):self.r0=float(np.linalg.norm(reference[0]-reference[1]))
    def value(self,xyz):
        delta=xyz[0]-xyz[1];r=float(np.linalg.norm(delta));unit=delta/r
        b=np.r_[unit,-unit];block=(np.eye(3)-np.outer(unit,unit))/r
        h=np.block([[block,-block],[-block,block]])
        first=self.r0**2/r**2;second=-2*self.r0**2/r**3
        return np.array([self.r0**2*(1/self.r0-1/r)]),(first*b)[:,None],(first*h+second*np.outer(b,b))[:,:,None]


class EmbeddedFragment:
    def __init__(self,local,indices,embedding,reference,masses):
        self.atoms=tuple(ATOMS);self.local=local;self.indices=np.asarray(indices,int)
        source=embedding[self.indices];self.center=np.average(source,axis=0,weights=masses)
        self.destination=np.average(reference,axis=0,weights=masses)
        u,_,vt=np.linalg.svd(((source-self.center)*masses[:,None]).T@(reference-self.destination))
        fix=np.eye(3);fix[-1,-1]=np.linalg.det(u@vt);self.rotation=u@fix@vt
        self.transform=np.zeros((reference.size,embedding.size))
        for i,j in enumerate(self.indices):self.transform[3*i:3*i+3,3*j:3*j+3]=self.rotation.T
    def __call__(self,xyz):
        x=(xyz[self.indices]-self.center)@self.rotation+self.destination
        p=self.local(x);t=self.transform
        return NativePicPoint(p.energy_hartree,t.T@p.gradient_hartree_per_bohr,t.T@p.hessian_hartree_per_bohr2@t)


class FragmentSum:
    atoms=tuple(ATOMS)
    def __init__(self,fields):self.fields=fields
    def __call__(self,xyz):
        points=[f(xyz) for f in self.fields]
        return NativePicPoint(sum(p.energy_hartree for p in points),
            sum(p.gradient_hartree_per_bohr for p in points),sum(p.hessian_hartree_per_bohr2 for p in points))


def stationary_model(raw,definition,mass,name,atoms):
    xyz=raw['xyz'];frequency=raw.get('frequencies_cm',raw.get('harmonic_frequencies_cm'))
    l=raw['vectors']/np.repeat(np.sqrt(mass),3)[:,None]*np.sqrt(KANG/abs(frequency))[None,:]
    if definition is None:
        kernel=BondDisplacement(xyz)
        def geometry(q):return xyz+(l@q).reshape(xyz.shape),l,np.zeros((xyz.size,len(q),len(q)))
    else:
        kernel=NativeInternalDisplacement(definition,xyz)
        geometry=chart_map(definition,xyz,mass,l,FOLDER/(name+'_geometry'))
    target=FOLDER/(name+'_native_fourjet.npz')
    if target.exists():
        d=np.load(target);quartic=NativeCoordinateQuartic(d['quadratic'],d['cubic'],d['quartic'])
    else:
        quartic=NativeCoordinateQuartic.from_geometry_realization(
            raw['hessian']/CM_PER_HARTREE,raw['cubic']/CM_PER_HARTREE,raw['quartic']/CM_PER_HARTREE,kernel,geometry)
        np.savez_compressed(target,quadratic=quartic.quadratic,cubic=quartic.cubic,quartic=quartic.quartic)
    n=len(frequency)
    return NativeLocalField(atoms,kernel,0.,np.zeros(n),quartic.quadratic,quartic)


def anchor_jets(geometries):
    pes=PublicSurface(CASE);packets=[];report=FOLDER/'anchor_recovery.json'
    audit=json.loads(report.read_text())['rows'] if report.exists() else []
    for arc,xyz in geometries:
        target=FOLDER/f'cartesian_anchor_{arc:+.2f}.npz'
        if target.exists():packets.append(dict(np.load(target)));continue
        calls=0
        def jet(x):
            nonlocal calls
            p=np.empty(1,order='F');g=np.empty((1,len(x),3),order='F');d=np.empty((1,1,len(x),3),order='F')
            flag=ctypes.c_int(1);pes.function(np.asfortranarray(x),ctypes.byref(flag),p,g,d);calls+=1
            return float(p[0]/27.211386),g[0].ravel()/51.422067/BOHR_TO_ANGSTROM
        e,g=jet(xyz);h=np.zeros((xyz.size,xyz.size));step=1e-4
        for i,d in enumerate(np.eye(xyz.size)*step):h[:,i]=(jet(xyz+d.reshape(xyz.shape))[1]-jet(xyz-d.reshape(xyz.shape))[1])/(2*step)
        packet=dict(arc=arc,xyz=xyz,energy=e,gradient=g,hessian=(h+h.T)/2)
        np.savez_compressed(target,**packet);packets.append(packet)
        audit.append(dict(arc=arc,analytic_gradient_calls=calls,Hessian_gradient_step_angstrom=step))
    if audit:report.write_text(json.dumps(dict(rows=audit,source_sha256=pes.hash,new_IRC_centers=0),indent=2)+'\n')
    return packets


def prepare():
    FOLDER.mkdir(parents=True,exist_ok=True);source=SOURCE/CASE
    raw=dict(np.load(BASE/CASE/'owner_aligned_fields/TS_field.npz'))
    path=json.loads((source/'path.json').read_text());points=path['points']+path['rejected_fields']
    # The same five existing anchors used in OH + CH4 and the frozen NH3 plan.
    arcs=[-.5,-.15,-.05,0.,.15,.5]
    definition_path=source/'TS.xyzin'
    definition=bond_change_analysis_definition(read_gic_definition_from_xyzin(definition_path),
        atom_symbols=ATOMS,symmetry_operations=_symmetry_operations(read_sectioned_lines(definition_path)))
    geometries=[(arc,raw['xyz'] if arc==0 else np.asarray(next(r for r in points if float(r['arc_A_sqrt_amu'])==arc)['xyz_A'])) for arc in arcs]
    local=[];checks=[]
    for packet in anchor_jets(geometries):
        field=NativeLocalField.from_cartesian_jet(ATOMS,NativeInternalDisplacement(definition,packet['xyz']),
            packet['xyz'],packet['energy'],packet['gradient'],packet['hessian'])
        if float(packet['arc'])==0.:
            ts=stationary_model(raw,definition,MASS,'TS',ATOMS);ts.energy=packet['energy'];field=ts
        p=field(packet['xyz']);checks.append(dict(arc=float(packet['arc']),
            gradient_residual=float(np.max(abs(p.gradient_hartree_per_bohr/BOHR_TO_ANGSTROM-packet['gradient']))),
            Hessian_residual=float(np.max(abs(p.hessian_hartree_per_bohr2/BOHR_TO_ANGSTROM**2-packet['hessian'])))))
        local.append(field)
    refs=json.loads((source/'references.json').read_text());products=json.loads((source/'product_references.json').read_text())
    rx=np.asarray(refs['reactant_embedded_xyz_A']);px=np.asarray(products['product_embedding_xyz_A'])
    indices=np.asarray(refs['reactant_molecular_indices'])
    rraw=dict(np.load(source/'reactant_full_field.npz'))
    rfield=stationary_model(rraw,read_gic_definition_from_xyzin(source/'reactant.xyzin'),MASS[indices],'reactant',[ATOMS[i] for i in indices])
    rfield.energy=refs['reactant_energy_kcal']/EH_KCAL
    reactant=EmbeddedFragment(rfield,indices,rx,rraw['xyz'],MASS[indices]);fragments=[]
    for name in ('NH2','H2'):
        packet=dict(np.load(source/(name+'_product_field.npz')));ids=packet['source_atom_indices'].astype(int)
        df=read_gic_definition_from_xyzin(source/(name+'_product.xyzin')) if len(ids)>2 else None
        f=stationary_model(packet,df,MASS[ids],name,[ATOMS[i] for i in ids])
        if not fragments:f.energy=refs['reactant_energy_kcal']/EH_KCAL+products['electronic_product_limit_cm']/CM_PER_HARTREE
        fragments.append(EmbeddedFragment(f,ids,px,packet['xyz'],MASS[ids]))
    fields=[reactant,*local,FragmentSum(fragments)];xyz=[rx,*[x for _,x in geometries],px]
    progress=internal_progress(definition,path,xyz,masses=MASS)
    positions=np.array([progress.value(x) for x in xyz]);order=np.argsort(positions)
    model=NativeFieldPartition([fields[i] for i in order],positions[order],progress)
    (FOLDER/'local_jet_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    (FOLDER/'plan.json').write_text(json.dumps(dict(case=CASE,five_Hessian_arcs=[x for x in arcs if x],
        same_native_partition_and_C4_progress_as_OH_CH4=True,rate_target_fraction=.30,
        changed_rate_parameters=False,reference='same complete SCTST+SCT calculation on original PES; not experiment',
        source_DOI=SPEC['doi']),indent=2)+'\n')
    return model,raw


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):raise RuntimeError('verified compute host required')
    comparison.CASE=CASE;comparison.MASS=MASS;comparison.FOLDER=FOLDER
    comparison.identity_extra_files=[Path(__file__).resolve()]
    model,raw=prepare();report=comparison.acquire_fields(model,raw)
    if report['failed']:raise RuntimeError('unqualified native path nodes; no dropped fields')
    comparison.rates()
