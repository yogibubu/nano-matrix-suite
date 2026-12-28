"""Twelve-mode nonpolynomial TRINITY/LOCK candidate and quadrature controls."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import hashlib
import inspect
import time
import numpy as np
from scipy.linalg import eigh
from full_metric_benchmark_common import require_compute_host,lobatto,cut_modals,product_configurations,sampled_product_rule
from fluoroethylene_field import ResidentFluoroethyleneField,FluoroethyleneGeometry
from rovib_pair_dipole_control import PairDipoleControl
from rovib_polynomial_control import PolynomialControl,native_polynomials
from rovib_kinetic_polynomial_control import KineticPolynomialControl
from fluoroethylene_metric_control import metric_control
from matrix_trinity import RovibPointField,ContractedProductRule,FullMetricWeakForm,ContractedRovibStates
from matrix_pdvci import product_states
from matrix_rovib import coupled_contracted_rovibrational_lines


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--label',default='fine')
    p.add_argument('--chart',choices=['rectilinear','curvilinear'],default='curvilinear')
    p.add_argument('--cutoff',type=float,default=3500);p.add_argument('--power',type=int,default=16)
    p.add_argument('--seed',type=int,default=701);p.add_argument('--width',type=float,default=3.5)
    p.add_argument('--grid',type=int,default=22);p.add_argument('--roots',type=int,default=40)
    p.add_argument('--bath-total',type=int,default=0,help='union the low-energy window with all-mode products through this total excitation')
    p.add_argument('--proposal',choices=['low','all'],default='low',help='joint importance mixture over low products or every candidate')
    p.add_argument('--control',choices=['pair','native','kinetic','kinetic-linear'],default='pair',help='exact polynomial quadrature controls; physical metric remains nonpolynomial')
    p.add_argument('--maximum-candidates',type=int,default=6000,help='explicit dense candidate ceiling, at most 6500 in this campaign')
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve();a.output.mkdir(parents=True,exist_ok=True)
    qualification=json.loads((root/'geometry_qualification.json').read_text())
    validation=json.loads((root/'field_validation.json').read_text())
    if not qualification['passed'] or not validation['fields'][a.label]['passed']:
        raise SystemExit('qualified geometry and independently validated resident field required')
    field_digest=hashlib.sha256((root/f'field_{a.label}.npz').read_bytes()).hexdigest()
    if validation['fields'][a.label].get('field_sha256')!=field_digest:
        raise SystemExit('validation must refer to the exact resident field fingerprint')
    geometry_digest=hashlib.sha256(Path(inspect.getfile(FluoroethyleneGeometry)).read_bytes()).hexdigest()
    if qualification.get('geometry_source_sha256')!=geometry_digest:
        raise SystemExit('geometry qualification must refer to the current coordinate implementation')
    implementations={Path(inspect.getfile(owner)).name:hashlib.sha256(Path(inspect.getfile(owner)).read_bytes()).hexdigest()
        for owner in (FullMetricWeakForm,PairDipoleControl,FluoroethyleneGeometry,cut_modals)}
    implementations[Path(__file__).name]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if a.control in ('native','kinetic','kinetic-linear'):implementations[Path(inspect.getfile(PolynomialControl)).name]=hashlib.sha256(Path(inspect.getfile(PolynomialControl)).read_bytes()).hexdigest()
    if a.control in ('kinetic','kinetic-linear'):
        for owner in (KineticPolynomialControl,metric_control):
            path=Path(inspect.getfile(owner));implementations[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    field=ResidentFluoroethyleneField(root,a.label,a.chart);n=12;levels=12
    name=f'CH2CHF_{a.label}_{a.chart}_E{a.cutoff:g}_p{a.power}_s{a.seed}_w{a.width:g}_g{a.grid}'
    if a.bath_total:name+=f'_b{a.bath_total}'
    if a.proposal=='all':name+='_all'
    if a.control=='native':name+='_native'
    if a.control=='kinetic':name+='_kinetic'
    if a.control=='kinetic-linear':name+='_kinetic1'
    rawpath=a.output/(name+'_raw.npz');metapath=rawpath.with_suffix('.json')
    signature=hashlib.sha256((root/f'field_{a.label}.npz').read_bytes()+(root/'reference.json').read_bytes()).hexdigest()
    t0=time.monotonic()
    if rawpath.exists():
        cache=np.load(rawpath)
        if str(cache['field_sha256'])!=signature:raise ValueError('completed candidate checkpoint field mismatch')
        raw={key:cache[key] for key in ('hamiltonian_cm','coriolis_cm','rotational_cm','dipole_debye','overlap')}
        rows=cache['configurations'];meta=json.loads(metapath.read_text())
        if meta['implementation_sha256']!=implementations:raise ValueError('completed candidate checkpoint implementation mismatch')
        print('RESUME',name,flush=True)
    else:
        axes=[lobatto(a.grid,(-a.width,a.width)) for _ in range(n)]
        blocks,_,one_matrix=cut_modals(axes,np.zeros(n),field,levels,pair_reference=False)
        probes=np.array([(0,)*n]+[tuple(level if j==i else 0 for j in range(n)) for i in range(n) for level in range(1,levels)])
        diagonal=np.diag(one_matrix(probes)).real;gaps=np.r_[0.,diagonal[1:]-diagonal[0]]
        modal=[]
        for i in range(n):
            energies=np.r_[0.,gaps[1+i*(levels-1):1+(i+1)*(levels-1)]]
            modal.append(SimpleNamespace(active_size=levels,virtual_size=levels,energies_cm=energies))
        rows=np.array(product_states(tuple(modal),use_virtual_space=True,energy_cutoff_cm=a.cutoff),int)
        energy_window_size=len(rows)
        if a.bath_total:
            if not 1<=a.bath_total<=5:raise ValueError('declared all-mode bath total must be 1 through 5')
            bath=product_configurations([levels]*n,a.bath_total)
            combined=set(map(tuple,rows))|set(map(tuple,bath))
            rows=np.array(sorted(combined,key=lambda row:(sum(modal[i].energies_cm[row[i]] for i in range(n)),row)),int)
        if not 1<=a.maximum_candidates<=6500:raise ValueError('candidate budget must be 1 through 6500')
        if len(rows)>a.maximum_candidates:raise MemoryError('declared dense candidate budget exceeded; use a narrower explicit energy domain')
        blocks,reference,reference_matrix=cut_modals(axes,np.zeros(n),field,levels,pair_reference=a.control=='pair')
        if a.control in ('native','kinetic','kinetic-linear'):
            potential,dipole=native_polynomials(root,field,a.label)
            if a.control in ('kinetic','kinetic-linear'):
                metric,ell0,ell1=metric_control(root,field)
                control=KineticPolynomialControl(field,blocks,rows,potential,dipole,metric,ell0,
                    ell1 if a.control=='kinetic-linear' else None)
            else:control=PolynomialControl(field,blocks,rows,reference,reference_matrix,potential,dipole)
            reference_action=control.hamiltonian
        else:
            control=PairDipoleControl(field,axes,blocks,rows);reference_action=reference_matrix(rows)
        def reference_zero_dipole(q):
            f=reference(q)
            return RovibPointField(f.metric_cm,f.log_density_gradient,f.potential_cm,np.zeros((len(q),3)),f.coordinate_id,f.provenance)
        proposal_rows=rows if a.proposal=='all' else product_configurations([levels]*n,2)
        ids,prob=sampled_product_rule(blocks,proposal_rows,a.power,a.seed)
        rule=ContractedProductRule(blocks,rows,control,coordinate_id=field.coordinate_id,
            indices=ids,probabilities=prob,batch_size=256,maximum_workspace_bytes=32*1024**3)
        producer=FullMetricWeakForm(rule,reference_hamiltonian=reference_action,
            reference_field=control.reference_field if a.control in ('native','kinetic','kinetic-linear') else reference_zero_dipole)
        print('START',name,'candidate count',len(rows),'samples',len(ids),flush=True)
        raw=producer.project();raw['dipole_debye']+=control.matrix
        # Exact Cs averaging, using the reference's verified mode characters.
        chars=np.array(field.record['mode_reflection_characters']);labels=np.prod(chars[None,:]**rows,axis=1)
        pair=labels[:,None]*labels[None,:];polar=np.array([1,1,-1]);axial=-polar
        removed={}
        def clean(value,character,key):
            allowed=pair==character;removed[key]=float(np.max(abs(value[~allowed]),initial=0))
            return value*allowed
        raw['hamiltonian_cm']=clean(raw['hamiltonian_cm'],1,'H_cm')
        raw['coriolis_cm']=np.array([clean(raw['coriolis_cm'][i],axial[i],f'C{i}_cm') for i in range(3)])
        raw['rotational_cm']=np.array([[clean(raw['rotational_cm'][i,j],axial[i]*axial[j],f'R{i}{j}_cm') for j in range(3)] for i in range(3)])
        raw['dipole_debye']=np.array([clean(raw['dipole_debye'][i],polar[i],f'D{i}_D') for i in range(3)])
        complete=all(any(tuple(row)==tuple(int(j==i) for j in range(n)) for row in rows) for i in range(n))
        meta=dict(host=host,molecule='CH2=CHF',vibrational_modes=n,field_sha256=signature,
            implementation_sha256=implementations,
            field_label=a.label,chart=a.chart,curvilinear_chart_kind=field.geometry.chart_kind,
            cutoff_cm=a.cutoff,power=a.power,seed=a.seed,width=a.width,grid=a.grid,
            all_mode_bath_total=a.bath_total,energy_window_size=energy_window_size,
            proposal=a.proposal,proposal_reference_products=len(proposal_rows),
            exact_control=a.control,
            maximum_candidate_budget=a.maximum_candidates,
            basis_count=len(rows),all_mode_fundamentals_present=complete,full_tensor_nodes=a.grid**n,
            samples=len(ids),symmetry_projection_removed=removed,seconds=time.monotonic()-t0,
            mode_characters=[chars.tolist()],axial_characters=[axial.tolist()],polar_characters=[polar.tolist()],
            source_coverage=field.provenance,
            electronic_evaluations=0)
        np.savez_compressed(rawpath,**raw,configurations=rows,field_sha256=signature)
        metapath.write_text(json.dumps(meta,indent=2)+'\n')
    e,u=eigh(raw['hamiltonian_cm'],subset_by_index=(0,min(a.roots,len(rows))-1))
    c=np.einsum('iv,aij,jw->avw',u.conj(),raw['coriolis_cm'],u,optimize=True)
    r=np.einsum('iv,abij,jw->abvw',u.conj(),raw['rotational_cm'],u,optimize=True)
    d=np.einsum('iv,aij,jw->avw',u.conj(),raw['dipole_debye'],u,optimize=True)
    states=ContractedRovibStates(e-e[0],u,c,r,d,field.coordinate_id,field.provenance,{})
    lines=coupled_contracted_rovibrational_lines(states,0,1,upper_vibrations=range(1,min(12,len(e))))
    dominant=np.argmax(abs(u)**2,axis=0)
    report=dict(provenance=meta,origins_cm=(e-e[0]).tolist(),dominant_products=rows[dominant].tolist(),
        dominant_weights=abs(u[dominant,np.arange(len(e))]).tolist(),lines=list(lines.lines),
        contracted_vibrations=len(e),total_seconds=time.monotonic()-t0,
        scope='finite common VPT2 model; retained-vibration cutoff still requires direct coupled/adaptive control')
    (a.output/(name+'_summary.json')).write_text(json.dumps(report,indent=2)+'\n')
    print('DONE',name,'origins',(e-e[0])[:12].tolist(),flush=True)


if __name__=='__main__':main()
