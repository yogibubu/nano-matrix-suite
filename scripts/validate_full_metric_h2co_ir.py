"""Six-mode published-surface H2CO intensities and adaptive PDVCI validation.

WHB2017 PES + unmodified AYTY2015 DMS. No new electronic calculations.
Separate candidate, quadrature, retained-state and adaptive error controls.
"""
from pathlib import Path
import argparse
from dataclasses import asdict
import hashlib
import json
import time
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from full_metric_benchmark_common import (
    require_compute_host, lobatto, cut_modals, product_configurations,
)
from benchmark_full_metric_h2co import (
    setup, MolecularField, NormalMolecularField, normal_chart, BOHR,
)
from h2co_published_dipole import PublishedH2CODipole
from matrix_trinity import RovibPointField, ContractedProductRule, FullMetricWeakForm, ContractedRovibStates
from matrix_pdvci import DressedSelectionSettings, solve_dressed_selected_vci, second_order_effective_property
from matrix_rovib import coupled_contracted_rovibrational_lines
from matrix_rovib.herman_wallis import fundamental_rovibrational_lines
from validate_adaptive_full_metric_hdo import FiniteOperator, serial


class DipoleField:
    def __init__(self, base, chart, dipole):
        self.base=base; self.chart=chart; self.normal=NormalMolecularField(base,chart)
        self.transform=np.array(chart['transform']); self.dipole=dipole
        self.coordinate_id=self.normal.coordinate_id+':AYTY2015-DMS'
    def dipole_values(self,q):
        s=self.base.reference+np.asarray(q)@self.transform.T
        x,_=self.base.embedded(s)
        return self.dipole.cartesian(x*BOHR)
    def __call__(self,q):
        f=self.normal(q)
        return RovibPointField(f.metric_cm,f.log_density_gradient,f.potential_cm,
            self.dipole_values(q),self.coordinate_id,
            'WHB2017 PES + original AYTY2015 DMS; common full-metric curvilinear-normal Eckart frame')


class DipolePairControl:
    """Exact one-/two-mode dipole cuts; sample only their full-field residual."""
    def __init__(self,field,axes,blocks,rows):
        self.field=field;self.axes=axes;self.one=[];self.pairs=[]
        self.d0=field.dipole_values(np.zeros((1,6)))[0]
        n=len(rows);self.matrix=self.d0[:,None,None]*np.eye(n)
        for i,(x,_,_) in enumerate(axes):
            q=np.zeros((len(x),6));q[:,i]=x
            delta=field.dipole_values(q)-self.d0
            self.one.append(delta)
            mask=np.ones((n,n),bool)
            for k in range(6):
                if k!=i:mask &= rows[:,None,k]==rows[None,:,k]
            u=blocks[i].values;ids=rows[:,i]
            for a in range(3):
                small=u.T@(delta[:,a,None]*u)
                self.matrix[a]+=small[ids[:,None],ids[None,:]]*mask
        for i in range(6):
            for j in range(i+1,6):
                xi,xj=axes[i][0],axes[j][0]
                q=np.zeros((len(xi),len(xj),6));q[:,:,i]=xi[:,None];q[:,:,j]=xj[None,:]
                delta=field.dipole_values(q.reshape(-1,6)).reshape(len(xi),len(xj),3)
                delta-=self.d0+self.one[i][:,None,:]+self.one[j][None,:,:]
                self.pairs.append((i,j,delta))
                mask=np.ones((n,n),bool)
                for k in range(6):
                    if k not in (i,j):mask &= rows[:,None,k]==rows[None,:,k]
                u=np.kron(blocks[i].values,blocks[j].values)
                ids=rows[:,i]*blocks[j].values.shape[1]+rows[:,j]
                for a in range(3):
                    small=u.T@(delta[:,:,a].reshape(-1,1)*u)
                    self.matrix[a]+=small[ids[:,None],ids[None,:]]*mask
    def values(self,q):
        indices=[];value=np.broadcast_to(self.d0,(len(q),3)).copy()
        for i,(x,_,_) in enumerate(self.axes):
            ids=np.searchsorted(x,q[:,i]);ids=np.clip(ids,0,len(x)-1)
            if np.max(abs(x[ids]-q[:,i]))>1e-12:raise ValueError('dipole control requested off its exact finite rule')
            indices.append(ids);value+=self.one[i][ids]
        for i,j,delta in self.pairs:value+=delta[indices[i],indices[j]]
        return value
    def __call__(self,q):
        f=self.field(q)
        return RovibPointField(f.metric_cm,f.log_density_gradient,f.potential_cm,
            f.dipole_debye-self.values(q),f.coordinate_id,f.provenance+'; exact pair-dipole control residual')


def qualified_chart(chart):
    """Remove finite-difference symmetry leakage from the saved tangent modes.

    The original checkpoint/chart is preserved. Projection uses the explicit
    C2v action in valence coordinates, not frequencies as symmetry labels.
    """
    swap=np.eye(6)[[0,2,1,4,3,5]];swap[5,5]=-1
    reflect=np.diag([1,1,1,1,1,-1])
    transform=np.array(chart['transform']); inverse=np.linalg.inv(transform)
    signs=[np.where(np.diag(inverse@op@transform)>0,1,-1) for op in (swap,reflect)]
    adapted=np.empty_like(transform)
    for i in range(6):
        vector=transform[:,i]
        adapted[:,i]=(vector+signs[0][i]*swap@vector+signs[1][i]*reflect@vector
            +signs[0][i]*signs[1][i]*swap@reflect@vector)/4
    result=dict(chart)
    result['transform']=adapted.tolist()
    result['symmetry_adaptation_max_change']=float(np.max(abs(adapted-transform)))
    result['symmetry_adaptation']='explicit C2v tangent projectors; preserve original finite-difference chart/checkpoints'
    return result


def molecular_symmetry(field):
    # Explicit C2v generators in the source valence and Cartesian charts.
    swap=np.eye(6)[[0,2,1,4,3,5]];swap[5,5]=-1
    reflect=np.diag([1,1,1,1,1,-1])
    cart_ops=(np.diag([-1.,-1.,1.]),np.diag([1.,-1.,1.]))
    inverse=np.linalg.inv(field.transform)
    mode=[];polar=[];axial=[];purity=[]
    for native,cart in zip((swap,reflect),cart_ops):
        rep=inverse@native@field.transform
        signs=np.where(np.diag(rep)>0,1,-1)
        purity.append(float(np.max(abs(rep-np.diag(signs)))))
        body=field.base.principal.T@cart@field.base.principal
        p=np.where(np.diag(body)>0,1,-1)
        if np.max(abs(body-np.diag(p)))>1e-8:raise ValueError('reference body axes do not resolve C2v')
        mode.append(signs);polar.append(p);axial.append(p*round(np.linalg.det(cart)))
    mode=np.array(mode);polar=np.array(polar);axial=np.array(axial)
    if max(purity)>1e-5:raise ValueError(('normal chart has unresolved mode symmetry',purity))
    rng=np.random.default_rng(751);q=rng.normal(size=(12,6))*.08;original=field(q)
    checks=[]
    for signs,p,a in zip(mode,polar,axial):
        transformed=field(q*signs)
        full=np.diag(np.r_[signs,a])
        checks.append(dict(metric_cm=float(np.max(abs(transformed.metric_cm-full@original.metric_cm@full))),
            dipole_D=float(np.max(abs(transformed.dipole_debye-original.dipole_debye*p))),
            potential_cm=float(np.max(abs(transformed.potential_cm-original.potential_cm)))))
    if any(c['metric_cm']>1e-5 or c['dipole_D']>1e-7 or c['potential_cm']>1e-4 for c in checks):
        raise ValueError(('full field symmetry covariance failed',checks))
    return mode,polar,axial,dict(mode_characters=mode.tolist(),polar_characters=polar.tolist(),
        axial_characters=axial.tolist(),normal_chart_purity=purity,finite_field_covariance=checks)


def project_symmetry(raw,rows,mode,polar,axial):
    labels=np.prod(mode[:,None,:]**rows[None,:,:],axis=2)
    pair=labels[:,:,None]*labels[:,None,:]
    removed={}
    def clean(matrix,character,key):
        mask=np.all(pair==np.asarray(character)[:,None,None],axis=0)
        removed[key]=float(np.max(abs(matrix[~mask]),initial=0))
        return matrix*mask
    raw['hamiltonian_cm']=clean(raw['hamiltonian_cm'],[1,1],'H_cm')
    raw['coriolis_cm']=np.array([clean(raw['coriolis_cm'][a],axial[:,a],f'C{a}_cm') for a in range(3)])
    raw['rotational_cm']=np.array([[clean(raw['rotational_cm'][a,b],axial[:,a]*axial[:,b],f'R{a}{b}_cm') for b in range(3)] for a in range(3)])
    raw['dipole_debye']=np.array([clean(raw['dipole_debye'][a],polar[:,a],f'D{a}_D') for a in range(3)])
    return removed


def contracted(raw,energies,vectors,identity,*,wave=None):
    def transform(a):
        if wave is not None:a=second_order_effective_property(a,wave)
        return vectors.conj().T@a@vectors
    c=np.array([transform(a) for a in raw['coriolis_cm']])
    r=np.array([[transform(a) for a in row] for row in raw['rotational_cm']])
    d=np.array([transform(a) for a in raw['dipole_debye']])
    return ContractedRovibStates(energies-energies[0],vectors,c,r,d,identity,'common published PES/DMS',{})


def compare_lines(reference,result):
    ref={(r['lower_vibration'],r['upper_vibration'],r['lower_level'],r['upper_level']):r for r in reference.lines}
    lines=[]
    for row in result.lines:
        key=(row['lower_vibration'],row['upper_vibration'],row['lower_level'],row['upper_level'])
        if key not in ref or ref[key]['strength_D2']<1e-8:continue
        r=ref[key]
        lines.append(dict(upper_vibration=key[1],upper_level=key[3],frequency_cm=r['frequency_cm'],
            reference_strength_D2=r['strength_D2'],frequency_error_cm=row['frequency_cm']-r['frequency_cm'],
            relative_strength_error=row['strength_D2']/r['strength_D2']-1))
    if not lines:raise ValueError('no common allowed lines')
    return dict(lines=lines,maximum_frequency_error_cm=max(abs(r['frequency_error_cm']) for r in lines),
        maximum_relative_strength_error=max(abs(r['relative_strength_error']) for r in lines))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True)
    p.add_argument('--dipole',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--total',type=int,default=4);p.add_argument('--power',type=int,default=16)
    p.add_argument('--seed',type=int,default=701);p.add_argument('--roots',type=int,default=24)
    p.add_argument('--cases',nargs='+',default=['loose','medium','tight'])
    p.add_argument('--assemble-only',action='store_true')
    p.add_argument('--no-dipole-control',action='store_true')
    p.add_argument('--expanded-box',action='store_true')
    a=p.parse_args();host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    surface,record=setup(a.source,a.geometry)
    base=MolecularField(surface,np.array(record['reference_internal_bohr_radian']))
    chart=qualified_chart(normal_chart(base,a.geometry));dip=PublishedH2CODipole(a.dipole)
    (a.output/'qualified_normal_chart.json').write_text(json.dumps(chart,indent=2)+'\n')
    field=DipoleField(base,chart,dip);mode,polar,axial,symmetry=molecular_symmetry(field)
    widths=np.array([4.,3.6,3.6,3.6,4.,4.]) if a.expanded_box else np.full(6,3.5)
    name=f'h2co_ir_N{a.total}_p{a.power}_s{a.seed}'+('_wide' if a.expanded_box else '')+('' if a.no_dipole_control else '_dcv2')
    path=a.output/(name+'_raw.npz');meta=a.output/(name+'_raw.json')
    rows=product_configurations([10]*6,a.total)
    signature=dict(pes=surface.hashes,dipole=dip.sha256,chart=chart,pair_dipole_control=not a.no_dipole_control)
    if a.expanded_box:signature['expanded_widths']=widths.tolist()
    source_hash=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    start=time.monotonic()
    if path.exists():
        saved=np.load(path)
        if str(saved['source_hash'])!=source_hash or not np.array_equal(saved['configurations'],rows):
            raise ValueError('candidate checkpoint source mismatch')
        raw={key:saved[key] for key in ('hamiltonian_cm','overlap','coriolis_cm','rotational_cm','dipole_debye')}
        provenance=json.loads(meta.read_text());print('RESUME',path.name,flush=True)
    else:
        axes=[lobatto(22,(-width,width)) for width in widths]
        blocks,reference,reference_matrix=cut_modals(axes,np.zeros(6),field,10,pair_reference=True)
        if not a.no_dipole_control:
            control=DipolePairControl(field,axes,blocks,rows)
            def zero_dipole_reference(q):
                f=reference(q)
                return RovibPointField(f.metric_cm,f.log_density_gradient,f.potential_cm,
                    np.zeros((len(q),3)),f.coordinate_id,f.provenance+'; dipole reference handled by exact pair integrals')
            target=control;reference_callback=zero_dipole_reference
        else:
            target=field;reference_callback=reference
        prior=a.geometry/('normal_pairs_'+('wide_' if a.expanded_box else '')+f'h2co_N{a.total}_p{a.power}_s{a.seed}.npz')
        if prior.exists():
            cache=np.load(prior);ids=cache['indices'];prob=cache['probabilities']
        else:
            from full_metric_benchmark_common import sampled_product_rule
            ids,prob=sampled_product_rule(blocks,product_configurations([10]*6,2),a.power,a.seed)
        rule=ContractedProductRule(blocks,rows,target,coordinate_id=field.coordinate_id,
            indices=ids,probabilities=prob,batch_size=512,maximum_workspace_bytes=32*1024**3)
        producer=FullMetricWeakForm(rule,reference_hamiltonian=reference_matrix(rows),reference_field=reference_callback)
        print('ASSEMBLING',name,'products',len(rows),'samples',len(ids),flush=True)
        raw=producer.project()
        if not a.no_dipole_control:raw['dipole_debye']+=control.matrix
        raw_e=eigh(raw['hamiltonian_cm'],subset_by_index=(0,9),eigvals_only=True)
        prior_error=None
        if prior.exists():prior_error=float(np.max(abs(raw_e-raw_e[0]-cache['energies'][:10])))
        removed=project_symmetry(raw,rows,mode,polar,axial)
        provenance=dict(host=host,source_hash=source_hash,dipole_sha256=dip.sha256,
            total=a.total,power=a.power,seed=a.seed,candidates=len(rows),samples=len(ids),
            full_tensor_nodes=22**6,symmetry=symmetry,symmetry_projection_removed=removed,
            earlier_checkpoint_origin_reproduction_cm=prior_error,seconds=time.monotonic()-start,
            exact_pair_dipole_control=not a.no_dipole_control,
            coordinate_half_widths=widths.tolist(),
            method='WHB2017 PES + AYTY2015 DMS, complete metric, curvilinear-normal q, C2v group-average projection',
            electronic_evaluations=0)
        np.savez_compressed(path,**raw,configurations=rows,source_hash=source_hash)
        meta.write_text(json.dumps(provenance,indent=2)+'\n')
        print('ASSEMBLED',name,provenance['seconds'],'prior error',prior_error,flush=True)
    if a.assemble_only:return
    count=min(40,len(rows));e,u=eigh(raw['hamiltonian_cm'],subset_by_index=(0,count-1))
    exact=contracted(raw,e,u,field.coordinate_id)
    # Unique maximum-overlap product labels; numerical labels do not establish
    # a pure-state assignment in an anharmonic polyad.
    ii,jj=linear_sum_assignment(-abs(u.T)**2);parents=tuple(tuple(map(int,rows[j])) for j in jj[np.argsort(ii)])
    parent_weights=abs(u[jj[np.argsort(ii)],np.arange(count)])**2
    exact_lines=coupled_contracted_rovibrational_lines(exact,0,1,upper_vibrations=range(1,min(a.roots,16)))
    small=contracted(raw,e[:a.roots],u[:,:a.roots],field.coordinate_id)
    small_lines=coupled_contracted_rovibrational_lines(small,0,1,upper_vibrations=range(1,min(a.roots,16)))
    report=dict(provenance=provenance,origins_cm=exact.energies_cm.tolist(),
        parents=parents,parent_weights=parent_weights.tolist(),exact_lines=list(exact_lines.lines),
        retained_vibrational_control=compare_lines(exact_lines,small_lines),cases=[],hw=[])
    exact_case_lines=small_lines
    settings=dict(loose=(1e-2,1e-5,1e-7),medium=(1e-4,1e-7,1e-9),tight=(1e-6,1e-9,1e-11))
    states=tuple(tuple(map(int,row)) for row in rows);modes=tuple(object() for _ in range(6))
    hop=FiniteOperator(raw['hamiltonian_cm'],states,modes)
    props=tuple(FiniteOperator(d,states,modes) for d in raw['dipole_debye'])
    initial=tuple(row for row in states if sum(row)<=2)
    for case in a.cases:
        case_path=a.output/(name+'_'+case+'.json')
        if case_path.exists():
            c=json.loads(case_path.read_text())
            if c['roots']!=a.roots or c['source_hash']!=source_hash:raise ValueError('adaptive checkpoint mismatch')
            report['cases'].append(c);print('RESUME',case_path.name,flush=True);continue
        energy,weight,strength=settings[case]
        config=DressedSelectionSettings(roots=a.roots,maximum_iterations=100,promotion_batch=16,
            energy_score_threshold_cm=energy,wavefunction_weight_threshold=weight,
            property_strength_threshold=strength,maximum_external_amplitude=.15,workers=4)
        t=time.monotonic();result=solve_dressed_selected_vci(hop,states,initial,settings=config,selection_properties=props)
        overlap=u[:,:a.roots].conj().T@result.approximate_wavefunctions
        ii,jj=linear_sum_assignment(-abs(overlap)**2)
        match=jj[np.argsort(ii)]
        vectors=result.variational_eigenvectors[:,match]
        vectors=vectors*np.exp(-1j*np.angle(overlap[np.arange(a.roots),match]))[None,:]
        dressed=contracted(raw,result.energies_cm[match],vectors,field.coordinate_id,wave=result.wave_operator)
        lines=coupled_contracted_rovibrational_lines(dressed,0,1,upper_vibrations=range(1,min(a.roots,16)))
        comparison=compare_lines(exact_case_lines,lines)
        c=dict(name=case,roots=a.roots,source_hash=source_hash,settings=asdict(config),
            converged=result.converged,selected=len(result.variational_indices),external=len(rows)-len(result.variational_indices),
            seconds=time.monotonic()-t,minimum_reference_overlap=float(np.min(abs(overlap[np.arange(a.roots),match])**2)),
            iterations=[asdict(it) for it in result.iterations],line_comparison=comparison,
            origin_error_cm=float(np.max(abs(dressed.energies_cm-small.energies_cm))),
            retained_vibrational_roots=a.roots,lines=list(lines.lines))
        c['passed']=bool(c['converged'] and comparison['maximum_frequency_error_cm']<1e-4
            and comparison['maximum_relative_strength_error']<1e-4 and c['minimum_reference_overlap']>.9999)
        case_path.write_text(json.dumps(c,default=serial,indent=2)+'\n')
        report['cases'].append(c)
        np.savez_compressed(case_path.with_suffix('.npz'),selected=result.variational_indices,
            energies=dressed.energies_cm,coriolis=dressed.coriolis_cm,rotational=dressed.rotational_cm,dipole=dressed.dipole_debye)
        print('CASE',name,case,'P',c['selected'],'Q',c['external'],'line errors',
            comparison['maximum_frequency_error_cm'],comparison['maximum_relative_strength_error'],'passed',c['passed'],flush=True)
    # Resolved HW amplitudes for verified predominantly fundamental parents.
    if parents[0] != (0,)*6:raise ValueError('ground parent assignment failed')
    ff=exact.fundamental_field(parents)
    for mode_index in range(6):
        parent=tuple(int(i==mode_index) for i in range(6))
        if parent not in parents:continue
        root=parents.index(parent)
        if parent_weights[root]<.7:continue
        try:
            lines=fundamental_rovibrational_lines(ff,mode_index,j_values=(0,1,2),maximum_bytes=1024**3)
            for row in lines:
                ratio=row.pop('amplitude_ratio')
                row['amplitude_ratio_real']=None if ratio is None else float(ratio.real)
                row['amplitude_ratio_imag']=None if ratio is None else float(ratio.imag)
            report['hw'].append(dict(mode=mode_index,parent_root=root,parent_weight=float(parent_weights[root]),lines=lines))
        except ValueError as error:
            report['hw'].append(dict(mode=mode_index,parent_root=root,isolated_band_rejected=str(error)))
    report['passed']=report['cases'][-1]['passed']
    dest=a.output/(name+'_summary.json');dest.write_text(json.dumps(report,default=serial,indent=2)+'\n')
    np.savez_compressed(dest.with_suffix('.npz'),energies=exact.energies_cm,coefficients=u,
        coriolis=exact.coriolis_cm,rotational=exact.rotational_cm,dipole=exact.dipole_debye)
    print('SUMMARY',dest.name,'PASSED',report['passed'],flush=True)


if __name__=='__main__':main()
