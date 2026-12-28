"""Bind frozen evidence to the approved small regularity-first radial field.

Geometry-only preparation; no QM acquisition or coefficient fit is performed.
"""
import argparse,json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(configuration,case,physical_path,reference_path,output):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_engines.exppe_gaussian import ExpPEGaussianModel
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_engines.virtual_sites import mapped_sites
    from matrix_architect.capture_pair_seed import scaled_vdw_pair_references
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_kinetics.capture_pes import FragmentAngularGramChart,PairDistanceChart
    from matrix_kinetics.capture_local_orientation import gram_orientation_points
    from matrix_kinetics.capture_local_radial import LocalAnalyticRadialInteraction
    cfg=next(c for c in json.loads(configuration.read_text())['cases'] if c['id']==case)
    source=Path(cfg['source'])
    if sha256_file(source)!=cfg['source_sha256']:raise ValueError('QM fingerprint changed')
    data=np.load(source);xyz=data['xyz_angstrom'] if 'xyz_angstrom' in data else data['xyz']
    observations=data['observations'] if 'observations' in data else np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    frames=data['frames'];reference=ScanCompletedPairInteraction.from_dict(json.loads(reference_path.read_text()))
    physical=json.loads(physical_path.read_text())['parent']['pair']
    if physical.get('schema')=='matrix.bane.signed_local_radial_correction.v1':physical=physical['common']
    mapped=MappedExpPEGaussianModel.from_dict(physical);record=mapped.model.to_dict()
    record['epsilon_hartree']=[0.]*len(record['epsilon_hartree']);record['hardness_hartree']=None
    for key in ('attraction4_hartree','attraction6_hartree','attraction8_hartree'):
        if record.get(key) is not None:record[key]=[0.]*len(record[key])
    electro=MappedExpPEGaussianModel(mapped.atoms,mapped.recipes,ExpPEGaussianModel.from_dict(record))
    fg=mapped.model.fragment_ids[:len(mapped.atoms)]
    groups=tuple(tuple(map(int,np.flatnonzero(fg==i))) for i in (0,1))
    chart=FragmentAngularGramChart(groups);q,jac=chart.jets(xyz)
    extent=sum(np.mean(np.sum((xyz[0,list(g)]-xyz[0,list(g)].mean(0))**2,axis=1)) for g in groups)
    angular,_=gram_orientation_points(q,np.empty((len(xyz),0,q.shape[1])),np.ones(q.shape[1]),1+sum(map(len,groups)),extent)
    rp=reference.parent.residual;perms=getattr(rp,'symmetry_permutations',())
    atom_permutations=[]
    for permutation in perms or (tuple(range(len(reference.parent.chart.features(xyz[:1])[0]))),):
        mapping=np.arange(len(mapped.atoms))
        if isinstance(reference.parent.chart,PairDistanceChart):
            pairs=reference.parent.chart.pairs
            for i,(a,b) in enumerate(pairs):
                aa,bb=pairs[permutation[i]]
                if fg[a]!=fg[aa]:aa,bb=bb,aa
                mapping[a]=aa;mapping[b]=bb
        elif isinstance(reference.parent.chart,FragmentAngularGramChart):
            na,nb=map(len,groups)
            mapping[list(groups[0])]=np.array(groups[0])[np.array(permutation[1:1+na])-1]
            mapping[list(groups[1])]=np.array(groups[1])[np.array(permutation[1+na:1+na+nb])-1-na]
        else:raise ValueError('unsupported frozen reference chart')
        atom_permutations.append(tuple(map(int,mapping)))
    atom_permutations=tuple(sorted(set(atom_permutations)))
    curve_groups={}
    for patch in reference.patches:curve_groups.setdefault(tuple(sorted(patch.training_indices)),[]).append(patch)
    pivots=[];centers=[];curves=[];rx=[];rf=[];ry=[];ri=[]
    weights=mapped.model.radial_site_weights
    if weights is not None:
        indices=np.argmax(weights,axis=1)
        if not np.allclose(weights,np.eye(weights.shape[1])[indices],atol=1e-12,rtol=0):
            raise ValueError('mixed radial centers require declared radius provenance')
        site_atoms=tuple(mapped.model.atoms[i] for i in indices);site_ids=mapped.model.fragment_ids[indices]
    else:site_atoms=mapped.model.atoms;site_ids=mapped.model.fragment_ids
    for members,patches in sorted(curve_groups.items()):
        patch=min(patches,key=lambda p:float(abs(p.chart.features(xyz[list(members)])[:,1:]).max()))
        coordinates=patch.chart.features(xyz);nodes=np.asarray(patch.electronic.record['radii'])
        selected=np.flatnonzero((abs(coordinates[:,1:]).max(1)<=1e-7)&(coordinates[:,0]>=nodes[0]-1e-8)&(coordinates[:,0]<=nodes[-1]+1e-8))
        if len(selected)<3:raise ValueError('radial evidence is missing from its frozen geometry chart')
        selected=selected[np.argsort(coordinates[selected,0])];middle=int(selected[len(selected)//2]);ref=xyz[middle]
        o,a,p=patch.chart.frame_atoms;u=ref[a]-ref[o];u/=np.linalg.norm(u)
        v=ref[p]-ref[o];v-=u*(v@u);v/=np.linalg.norm(v);axes=np.stack((u,v,np.cross(u,v)))
        signs=np.asarray(patch.chart.reflection);direction=(patch.chart.position_axes[:,0]*signs)@axes
        origin=ref[o]+(patch.chart.origin*signs)@axes
        aug=mapped_sites(ref[None],mapped.recipes)[0];sites=aug if weights is None else weights@aug
        left=np.flatnonzero(site_ids==0);right=np.flatnonzero(site_ids==1)
        ia=int(left[np.argmin(np.linalg.norm(sites[left]-origin,axis=1))])
        ib=int(right[np.argmin(np.linalg.norm(sites[right]-ref[patch.chart.partner_atoms[0]],axis=1))])
        pivots.append((ia,ib));centers.append(angular[middle])
        radial=np.zeros_like(ref);radial[list(groups[1])]=direction
        for i in selected:
            coefficient=np.linalg.lstsq(frames[i].T,radial.ravel(),rcond=None)[0]
            value=float(coefficient@observations[i,1:])
            if 'gradients' in data:
                direct=float(data['gradients'][i,0]@radial.ravel())
                if abs(value-direct)>1e-8:raise ValueError('source radial-force projection is inconsistent')
            rx.append(xyz[i]);rf.append(radial.reshape(1,-1));ry.append([observations[i,0],value]);ri.append(int(i))
        curves.append(dict(source_indices=selected.tolist(),reference_patch_indices=list(members),
            source_radii=coordinates[selected,0].tolist(),direction=direction.tolist(),
            reference_index=middle,pivot_sites=[ia,ib]))
    centers=np.asarray(centers);images=[]
    for permutation in atom_permutations:
        iq=chart.features(xyz[:,permutation]);ia,_=gram_orientation_points(iq,np.empty((len(iq),0,iq.shape[1])),np.ones(iq.shape[1]),1+sum(map(len,groups)),extent);images.append(ia)
    distances=np.linalg.norm(np.concatenate(images)[:,None]-centers[None],axis=2)
    width=float(distances.min(1).max())
    if width==0:
        cd=np.linalg.norm(centers[:,None]-centers[None],axis=2);nonzero=cd[cd>0];width=float(nonzero.min()/2) if len(nonzero) else 1.
    references,radius_proof=scaled_vdw_pair_references(site_atoms,np.asarray(pivots),scale=1.)
    template=LocalAnalyticRadialInteraction(electro,chart,centers,np.full(len(centers),width),np.asarray(pivots),
        3.,np.zeros((len(centers),4)),atom_permutations,extent,np.asarray(references),'exp-gaussian-powers',.5,.85)
    output.mkdir(parents=True,exist_ok=True)
    request=dict(schema='matrix.capture.regularity-flux.v3.prepared',host=host,case=case,
        source_sha256=sha256_file(source),source=str(source),physical_sha256=sha256_file(physical_path),
        reference_sha256=sha256_file(reference_path),reference=str(reference_path),driver_sha256=sha256_file(__file__),
        construction_count=len(xyz),legacy_control_count=len(data['held']),radial_unique_configurations=len(set(ri)),
        radial_observation_count=len(ri),radial_curves=curves,parameter_count=4*len(curves),
        geometry_coverage_width=width,exponents_per_angstrom=[2.,3.,4.],
        inversion_projection=cfg['inversion_projection']=='identity_inversion_average',
        radius_provenance=radius_proof,new_qm=0,coefficient_solves=0)
    if (output/'request.json').exists() and json.loads((output/'request.json').read_text())!=request:
        raise ValueError('prepared input identity changed')
    atomic_json_write(output/'request.json',request,allow_nan=False)
    atomic_json_write(output/'template.json',template.to_dict(),allow_nan=False)
    np.savez_compressed(output/'observations.npz',xyz=xyz,frames=frames,observations=observations,
        radial_xyz=np.asarray(rx),radial_frames=np.asarray(rf),radial_observations=np.asarray(ry),
        radial_source_indices=np.asarray(ri),legacy_held=data['held'],ids=data['ids'])
    print(json.dumps({k:request[k] for k in ('case','construction_count','radial_curves','parameter_count','geometry_coverage_width','coefficient_solves')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('configuration','physical','reference','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--case',required=True);a=p.parse_args();run(a.configuration,a.case,a.physical,a.reference,a.output)
