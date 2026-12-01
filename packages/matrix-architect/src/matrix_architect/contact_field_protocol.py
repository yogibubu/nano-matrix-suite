"""Saved-data contact reconstruction and conservative extrapolation completion.

ORACLE/SMITH geometry and retained electronic records are inputs, never inferred
or reacquired here. Separate numerical evidence is required for promotion.
"""
import copy,hashlib,json,socket
from pathlib import Path
from types import SimpleNamespace
import numpy as np

def reconstruct_contact_response(a):
    """Fit only retained radial/angular jets against the frozen shell parent."""
    import torch
    from .capture_batch import FrozenCaptureInteraction,contact_pose_descriptors,BOHR_ANGSTROM
    from .contact_scan import ContactScanResponse
    from matrix_smith.fragment_response import fixed_contact_radius_geometries
    if socket.getfqdn().lower()!=a.host.lower():raise RuntimeError('verified remote compute host required')
    torch.set_num_threads(1);a.output.mkdir(exist_ok=True,parents=True)
    if any(a.output.iterdir()):
     raise FileExistsError('write a fresh response version')
    record=json.loads(a.model.read_text());data=np.load(a.targets);saved=np.load(a.jets);parent_record=copy.deepcopy(record)
    for key in ('contact_scan_patches','protected_gap_completions','protected_contact_walls'):parent_record.pop(key,None)
    parent=FrozenCaptureInteraction(parent_record);frames=saved['physical_frames'];x=data['xyz_angstrom'];held=set(data['validation_indices'].tolist());observations=np.c_[data['energy_hartree'],np.einsum('nki,ni->nk',frames,data['gradient_hartree_per_bohr'].reshape(len(x),-1))];membership=np.array(record['site_fragments'][:record['atom_count']]);moving=np.flatnonzero(membership==membership[record['angular_frame_atoms'][3]]);reports=[]
    for patch in record['contact_scan_patches']:
     k=patch['contact_index'];ids=np.array(patch['retained_indices'],int)
     if any(int(i)in held for i in ids):raise ValueError('an excluded point cannot supply response coefficients')
     labels=np.array(patch['response']['stencil_regions'],int);target_radius=max(patch['response']['radii']);pair=record['attachment_pairs'][k];xx=x[ids];ff=frames[ids];xt=torch.tensor(xx,dtype=torch.float64,requires_grad=True);z=contact_pose_descriptors(xt,record,unit=lambda v:v/torch.linalg.vector_norm(v,dim=-1)[:,None],stack=lambda v,axis:torch.stack(v,dim=axis));q=(z[:,6*k:6*k+5]-torch.tensor(patch['orientation_center'],dtype=torch.float64))@torch.tensor(patch['projection'],dtype=torch.float64);rr=torch.linalg.vector_norm(xt[:,pair[1]]-xt[:,pair[0]],dim=-1);coords=torch.column_stack((rr,q));jac=np.stack([torch.autograd.grad(coords[:,j].sum(),xt,retain_graph=True)[0].detach().numpy().reshape(len(ids),-1)for j in range(5)],axis=2)*BOHR_ANGSTROM;jac=np.einsum('nki,nip->nkp',ff,jac);r=rr.detach().numpy()
     def baseline(geometries):return parent(fixed_contact_radius_geometries(geometries,moving,pair,target_radius))
     common=np.c_[baseline(xx),np.zeros((len(ids),5))];refinement=0.
     for j in range(5):
      velocity=ff[:,j].reshape(xx.shape)*BOHR_ANGSTROM
      def derivative(h):return (baseline(xx+h*velocity)-baseline(xx-h*velocity))/(2*h)
      coarse=derivative(1e-5);fine=derivative(5e-6);refinement=max(refinement,float(abs(coarse-fine).max()));common[:,j+1]=(4*fine-coarse)/3
     if refinement>1e-7:raise ValueError('boundary pullback derivative is unresolved')
     residual=observations[ids]-common;coef=np.stack([np.linalg.lstsq(j,g,rcond=1e-12)[0]for j,g in zip(jac,residual[:,1:])]);candidates=[]
     for coordinate in ('R','inverse'):
      score=[]
      for label in np.unique(labels):
       members=np.flatnonzero(labels==label)
       for drop in members[1:-1]:
        keep=np.arange(len(ids))!=drop;fit=ContactScanResponse(r[keep],residual[keep,0],coef[keep,0],coef[keep,1:],labels[keep],coordinate=coordinate);e,g,_=fit.jets(r[[drop]],np.zeros((1,4)));score.extend(((jac[drop]@g[0]-residual[drop,1:])/1e-4).tolist());score.append(float((e[0]-residual[drop,0])/1e-4))
      candidates.append((float(np.mean(np.square(score))),coordinate))
     score,coordinate=min(candidates);response=ContactScanResponse(r,residual[:,0],coef[:,0],coef[:,1:],labels,coordinate=coordinate);patch['response']=response.to_dict();patch['baseline']='shell-parent';patch['moving_atoms']=moving.tolist();patch['reference_parent_id']=parent.potential_id;patch['selection']['coordinate']=coordinate;patch['selection']['candidates']=candidates;reports.append(dict(contact=k,retained_indices=ids.tolist(),selection=candidates,coordinate=coordinate,angular_covector_max=float(abs(coef[:,1:]).max()),boundary_derivative_refinement_max=refinement))
    field=FrozenCaptureInteraction(record);(a.output/'model.json').write_text(json.dumps(record));(a.output/'response_fit.json').write_text(json.dumps(dict(source_model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),source_targets_sha256=hashlib.sha256(a.targets.read_bytes()).hexdigest(),reference_parent_id=parent.potential_id,reports=reports,potential_id=field.potential_id,implementation_id=field.implementation_id,excluded_targets_used=False,new_electronic_jobs=0,physical_field_qualified=False),indent=2));return json.loads((a.output/'response_fit.json').read_text())


def complete_contact_extrapolation(a):
    """Fit a positive reference-preserving correction to numerical shape priors."""
    from scipy.spatial.distance import cdist
    from .capture_batch import FrozenCaptureInteraction,contact_pose_descriptors,capture_descriptors,inner_residual_window
    from .positive_completion import ProtectedGapCompletion,ForceCompatibleLowerEnvelope
    if socket.getfqdn().lower()!=a.host.lower():raise RuntimeError('verified remote compute host required')
    a.output.mkdir(exist_ok=False,parents=True);record=json.loads(a.model.read_text());previous=record.pop('protected_gap_completions',[]);base=FrozenCaptureInteraction(record);data=np.load(a.targets);train=np.setdiff1d(np.arange(len(data['xyz_angstrom'])),data['validation_indices']);x=data['xyz_angstrom'][train];z=capture_descriptors(x,record)[0];pose=contact_pose_descriptors(x,record);dimension=z.shape[1]
    def unique(values):
     centers=[]
     for row in values:
      if not centers or min(np.linalg.norm(np.array(centers)-row,axis=1))>1e-7:centers.append(row)
     return np.array(centers)
    def width(values):
     centers=unique(values);distance=cdist(centers,centers);np.fill_diagonal(distance,np.inf)
     if len(centers)<2:raise ValueError('distinct retained descriptors required for the fixed width rule')
     return .2*float(np.median(distance.min(axis=1)))
    length=base.residual.length;metric=length*width(z/length);groups=[dict(indices=list(range(dimension)),centers=unique(z).tolist(),length=metric.tolist())]
    for patch in record['contact_scan_patches']:
     k=patch['contact_index'];sigma=width(pose[:,6*k:6*k+5]);groups.append(dict(indices=list(range(dimension+5*k,dimension+5*(k+1))),centers=[patch['orientation_center']],length=[sigma]*5))

    support=dict(inner_radius_angstrom=a.inner_radius,outer_radius_angstrom=a.outer_radius,flat_order=a.flat_order)
    if a.envelope_power is not None:
     if a.envelope_power<2:raise ValueError('subleading R^-12 or faster positive support required')
     support=dict(kind='envelope',power=a.envelope_power)
    if a.curve_release_width is not None:
     if a.curve_release_width<=0:raise ValueError('positive reference-interval release width required')
     support['reference_intervals']=[dict(group=i+1,contact_index=patch['contact_index'],full_protection_radius_angstrom=max(patch['response']['radii']),zero_protection_radius_angstrom=max(patch['response']['radii'])+a.curve_release_width)for i,patch in enumerate(record['contact_scan_patches'])]
    if previous and (len(previous)!=1 or previous[0]['field']['groups']!=groups or previous[0]['radial_support']!=support):
     raise ValueError('refinement cannot change a frozen gap basis or its radial support')
    blank=ProtectedGapCompletion(groups,1.,gap_power=a.gap_power);floor=float(data['energy_hartree'][train].min()-1e-4);maximum=0.;used=0;sources=[]
    response_kind=getattr(a,'completion_response','localized-deficit')
    if response_kind not in ('constant','localized-deficit'):raise ValueError('unsupported positive completion response')
    deficit_width=1e-5
    shape_reference=None
    if a.force_compatible_jets is not None:
     saved=np.load(a.force_compatible_jets)
     shape_reference=ForceCompatibleLowerEnvelope.from_retained_jets(saved['descriptors'][train],saved['derivatives'][train],saved['observations'][train],length)
     if response_kind=='localized-deficit':shape_reference.smoothing_width=deficit_width
     record['shape_reference']=shape_reference.to_dict()
    for path in a.shape_geometries:
     xx=np.load(path)['xyz_angstrom'];sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),geometries=len(xx)))
     for start in range(0,len(xx),512):
      v=xx[start:start+512];energy=base(v);lower=np.full(len(v),floor)if shape_reference is None else shape_reference.values(capture_descriptors(v,record)[0]);bad=energy<lower
      if not np.any(bad):continue
      v=v[bad];energy=energy[bad];lower=lower[bad];zz=capture_descriptors(v,record)[0];pp=contact_pose_descriptors(v,record);coordinates=np.column_stack([zz]+[pp[:,6*k:6*k+5]for k in range(len(record['attachment_pairs']))]);radii=np.column_stack([np.linalg.norm(v[:,i]-v[:,j],axis=1)for i,j in record['attachment_pairs']]);gates=inner_residual_window(radii,a.inner_radius,a.outer_radius,flat_order=a.flat_order);amplitude=1-np.prod(1-gates,axis=1)
      if a.envelope_power is not None:amplitude=capture_descriptors(v,record)[1]**a.envelope_power
      protection=np.ones((len(v),len(groups)))
      for interval in support.get('reference_intervals',[]):protection[:,interval['group']]=inner_residual_window(radii[:,interval['contact_index']],interval['full_protection_radius_angstrom'],interval['zero_protection_radius_angstrom'])
      basis=amplitude*blank.basis_values(coordinates,protection)
      if np.any(basis<=1e-18):raise ValueError('shape inequality conflicts with a protected reference or lies outside the declared support')
      if response_kind=='localized-deficit':
       if shape_reference is None:raise ValueError('localized completion requires retained force jets')
       lower=shape_reference.smooth_values(zz,deficit_width)
       deficit=lower-energy
       basis*=deficit_width*np.logaddexp(0.,deficit/deficit_width)
       target=np.maximum(deficit,0.)
      else:target=lower+1e-4-energy
      maximum=max(maximum,float(max(target/basis)));used+=len(energy)
    old=[b['field']['coefficient']for b in previous if b.get('response','constant')==response_kind]
    coefficient=max(maximum*(1+1e-8),max(old,default=0.));field=ProtectedGapCompletion(groups,coefficient,gap_power=a.gap_power)
    block=dict(field=field.to_dict(),radial_support=support)
    if response_kind=='localized-deficit':block.update(response=response_kind,deficit_width_hartree=deficit_width)
    record['protected_gap_completions']=[block]
    if any(patch.get('baseline')=='shell-parent'for patch in record.get('contact_scan_patches',[])):
     parent_record=copy.deepcopy(record)
     for key in ('contact_scan_patches','protected_gap_completions','protected_contact_walls'):parent_record.pop(key,None)
     reference=FrozenCaptureInteraction(parent_record)
     for patch in record['contact_scan_patches']:
      if patch.get('baseline')=='shell-parent':patch['reference_parent_id']=reference.potential_id
    runtime=FrozenCaptureInteraction(record);(a.output/'model.json').write_text(json.dumps(record));report=dict(schema='matrix.architect.protected_capture_gap_fit.v1',potential_id=runtime.potential_id,implementation_id=runtime.implementation_id,completion_response=response_kind,coefficient=coefficient,coefficient_unit='dimensionless'if response_kind=='localized-deficit'else'hartree',shape_constraints=used,shape_sources=sources,protected_training_indices=train.tolist(),excluded_indices=data['validation_indices'].tolist(),excluded_targets_used=False,lower_bound_hartree=floor,physical_field_qualified=False,new_electronic_jobs=0,source_model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest());(a.output/'gap_fit.json').write_text(json.dumps(report,indent=2));return report


def run_contact_field_protocol(request_path):
    """KEYMAKER entry point with immutable inputs and explicit numerical stages."""
    source=Path(request_path).resolve();request=json.loads(source.read_text())
    if request.get('schema')!='matrix.architect.contact_field_request.v1':raise ValueError('unsupported contact-field request')
    if socket.getfqdn().lower()!=request['compute_host'].lower():raise ValueError('verified declared remote host required')
    def resolve(value):
        p=Path(value);return p if p.is_absolute()else source.parent/p
    for value,digest in request['input_sha256'].items():
        if hashlib.sha256(resolve(value).read_bytes()).hexdigest()!=digest:raise ValueError('changed contact-field input')
    mode=request['mode']
    required=['model','qualification']if mode=='qualify'else['model','targets','jets']
    if any(request[k]not in request['input_sha256']for k in required):raise ValueError('all scientific inputs must have a frozen digest')
    model=resolve(request['model']);output=resolve(request['output'])
    if mode=='qualify':
        from .capture_protocol import load_qualified_capture_field
        field,evidence=load_qualified_capture_field(model,resolve(request['qualification']))
        if output.exists():raise FileExistsError('write a new qualification result')
        output.mkdir(parents=True)
        result=dict(schema='matrix.architect.contact_field_result.v1',protocol_id='zaff-contact-field.v1',
            mode=mode,accepted=True,potential_id=field.potential_id,implementation_id=field.implementation_id,
            qualification=evidence,new_electronic_jobs=0)
    else:
        targets=resolve(request['targets']);jets=resolve(request['jets'])
        record=json.loads(model.read_text());data=np.load(targets,allow_pickle=False)
        held=data['validation_indices'];train=np.setdiff1d(np.arange(len(data['xyz_angstrom'])),held)
        if not len(held)or len(train)<2:raise ValueError('retained and excluded configurations required')
        options=SimpleNamespace(model=model,targets=targets,jets=jets,output=output,host=request['compute_host'])
        if mode=='reconstruct':result=reconstruct_contact_response(options)
        elif mode=='complete':
            pairs=record['attachment_pairs'];x=data['xyz_angstrom'][train]
            options.outer_radius=round(float(np.max(np.min([np.linalg.norm(x[:,i]-x[:,j],axis=1)for i,j in pairs],axis=0))),12)
            boundaries=[max(p['response']['radii'])for p in record['contact_scan_patches']]
            if not np.allclose(boundaries,boundaries[0],rtol=0,atol=1e-10):raise ValueError('declare a shared acquired outer contact boundary')
            options.inner_radius=float(boundaries[0]);options.gap_power=3;options.flat_order=6;options.envelope_power=None
            options.curve_release_width=round(max(float(np.max(np.diff(p['response']['radii'])))for p in record['contact_scan_patches']),12)
            options.force_compatible_jets=jets;options.shape_geometries=[resolve(p)for p in request['shape_geometries']]
            if any(p not in request['input_sha256']for p in request['shape_geometries']):
                raise ValueError('every numerical shape input must have a frozen digest')
            result=complete_contact_extrapolation(options)
        else:raise ValueError('contact-field mode must be reconstruct, complete or qualify')
        result=dict(result,schema='matrix.architect.contact_field_result.v1',protocol_id='zaff-contact-field.v1',mode=mode,accepted=False,new_electronic_jobs=0)
    result['request_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    (output/'protocol_result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
