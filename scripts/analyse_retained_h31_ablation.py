"""Three fixed-gauge retained-H31 mixing controls from saved HW matrices.

Reuse occupation transitions and canonical graded property contraction.
Tag H30--H21 cross terms separately from H21--H12 (higher rotational
order); keep the effective dipole fixed to isolate retained-state mixing.
No new field, electronic points, external diagonalization or P enlargement.
"""
from pathlib import Path
import argparse,json,hashlib,subprocess,sys
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import bmat,csr_matrix,diags
from calculate_normal_polyad_hw import load,encoded
from normalise_polyad_hw import array
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.occupation_operators import OccupationTransitionOperator
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_pdvci.effective import CanonicalWaveOperator,second_order_transition_property_orders,canonical_wave_operator


def external_second(ep,eq,pp,qp):
    """Existing normalized canonical contraction, through grade two only."""
    n=len(ep);den=ep[None,:]-eq[:,None]
    if np.min(abs(den))<=.01:raise ValueError('unresolved external pole')
    wave=CanonicalWaveOperator(tuple(range(n)),tuple(range(n,n+len(eq))),qp/den,np.zeros_like(qp))
    h0=diags(np.r_[ep,eq]);v=bmat([[csr_matrix(pp),csr_matrix(qp.conj().T)],[csr_matrix(qp),csr_matrix((len(eq),len(eq)))]],format='csr')
    return np.asarray(second_order_transition_property_orders((h0,v,csr_matrix(h0.shape)),wave,wave)[2],complex)


def internal_second(h0,v,p,q):
    wave=canonical_wave_operator(h0+v,np.asarray(p),np.asarray(q),denominator_floor=.01)
    return np.asarray(second_order_transition_property_orders((h0,v,np.zeros_like(h0)),wave,wave)[2],complex)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign
    source=root/'perturbative_normal_20261121_axial/operators_curvilinear.npz'
    o,checks,extra=load(source);len(o.frequencies_cm)
    A=o.h30+extra['reference_linear_potential'] if 'reference_linear_potential' in extra else o.h30
    polys=(A,*o.c21,*o.rotational_orders[1],*o.c31_bare)
    ext=root/'rotational_extension_20261121';out=root/'retained_h31_ablation_20261121';out.mkdir(exist_ok=True)
    rows=[];audits=[]
    for ju in range(1,6):
        d=ext/f'J{ju}';raw=json.loads((d/'curvilinear_physical.json').read_text());closed=json.loads((d/'curvilinear_physical_closed.json').read_text())
        saved=np.load(d/'curvilinear_physical.waves.npz');parents=np.array(raw['upper_parents'],int);nr=2*ju+1;np_=len(parents)*nr
        transition=OccupationTransitionOperator(polys,units='cm-1').transitions(parents,maximum_dense_bytes=1024**3)
        allstates=sorted(set(map(tuple,transition.final_occupations))|set(map(tuple,parents)))
        idx={s:i for i,s in enumerate(allstates)};count=len(allstates)
        u=saved['upper_rotation']
        aj=np.einsum('ik,akl,lj->aij',u.conj().T,np.asarray(angular_momentum_operators(ju)),u)
        angular2=[aj[i]@aj[j] for i in range(3) for j in range(3)]
        tag=[np.zeros((count*nr,np_),complex) for _ in range(4)]
        for parent,target,amp in zip(transition.initial_rows,transition.final_occupations,transition.amplitudes):
            dest=slice(idx[tuple(target)]*nr,(idx[tuple(target)]+1)*nr);col=slice(parent*nr,(parent+1)*nr)
            tag[0][dest,col]+=amp[0]*np.eye(nr)
            tag[1][dest,col]+=sum(amp[1+k]*aj[k] for k in range(3))
            tag[2][dest,col]+=sum(amp[4+k]*angular2[k] for k in range(9))
            tag[3][dest,col]+=sum(amp[13+k]*aj[k] for k in range(3))
        selected=np.array([idx[tuple(s)]*nr+k for s in parents for k in range(nr)])
        external=np.setdiff1d(np.arange(count*nr),selected)
        pp=[v[selected] for v in tag];qp=[v[external] for v in tag[:3]]
        hraw=list(map(array,raw['upper_hamiltonian_orders_cm']));ep=np.diag(hraw[0]).real
        vibr=(np.asarray(allstates)+.5)@o.frequencies_cm
        parent_energy=(parents[0]+.5)@o.frequencies_cm
        er=ep[:nr]-parent_energy;eq=(vibr[:,None]+er).reshape(-1)[external]
        den=ep[None,:]-eq[:,None]
        projected=sum(qp)/den
        lookup={tuple(s):i for i,s in enumerate(saved['occupations'])}
        wave=saved['upper_first'].reshape(len(saved['occupations']),nr,np_)
        image=np.array([wave[lookup[s]] for s in allstates]).reshape(count*nr,np_)[external]
        wave_error=float(np.max(abs(image-projected)))
        first_error=float(np.max(abs(sum(pp[:3])-hraw[1])))
        if wave_error>1e-10 or first_error>1e-8:raise ValueError(('tagged source mismatch',ju,wave_error,first_error))
        def cross(i,j):
            return (external_second(ep,eq,pp[i]+pp[j],qp[i]+qp[j])
                    -external_second(ep,eq,pp[i],qp[i])-external_second(ep,eq,pp[j],qp[j]))
        ac=cross(0,1);cr=cross(1,2)
        # Raw C and final C use different saved rotor gauges. Apply the exact
        # saved endpoint transformation, not a new rotor eigensolve.
        common=array(closed['endpoint_rotations'][1]);t=np.kron(np.eye(4),common.conj().T@u)
        direct=t@pp[3]@t.conj().T
        ac=t@ac@t.conj().T;cr=t@cr@t.conj().T
        tags=[t@v@t.conj().T for v in pp[:3]]
        h=list(map(array,closed['upper_hamiltonian_orders_cm']))
        pblock=np.arange(nr,4*nr);qblock=np.arange(nr)
        def inside_cross(i,j):
            return (internal_second(h[0],tags[i]+tags[j],pblock,qblock)
                    -internal_second(h[0],tags[i],pblock,qblock)-internal_second(h[0],tags[j],pblock,qblock))
        ac[np.ix_(pblock,pblock)]+=inside_cross(0,1)
        cr[np.ix_(pblock,pblock)]+=inside_cross(1,2)
        parity=np.repeat((-1.)**parents.sum(axis=1),nr)
        mask=(parity[:,None]!=parity[None,:]);mask[:nr]=False;mask[:,:nr]=False
        direct=np.where(mask,direct,0);induced=np.where(mask,ac,0);higher_rot=np.where(mask,cr,0)
        error=float(np.max(abs(np.where(mask,h[2],0)-direct-induced-higher_rot)))
        herm=max(float(np.max(abs(v-v.conj().T))) for v in (direct,induced,higher_rot))
        if error>1e-8 or herm>1e-9:raise ValueError(('H31/H33 reconstruction failed',ju,error,herm))
        np.savez_compressed(out/f'J{ju}_tagged_blocks.npz',direct_H31=direct,induced_H31=induced,higher_rotational_order=higher_rot)
        audits.append(dict(upper_J=ju,source_wave_error=wave_error,source_first_order_error_cm=first_error,
            reconstructed_odd_resonant_second_order_error_cm=error,hermiticity_error_cm=herm,
            direct_norm_cm=float(np.linalg.norm(direct,2)),induced_norm_cm=float(np.linalg.norm(induced,2)),
            preserved_higher_rotational_norm_cm=float(np.linalg.norm(higher_rot,2))))
        lower=list(map(array,closed['lower_hamiltonian_orders_cm']));el,vl=eigh(sum(lower))
        D=list(map(array,closed['retained_moment_orders_debye']))
        for label,subtract in (('full',np.zeros_like(direct)),('off',direct+induced),('induced_only',direct)):
            hh=[*h[:2],h[2]-subtract];eu,vu=eigh(sum(hh));m=[vl.conj().T@v@vu for v in D]
            record=dict(closed,retained_h31_variant=label,ablation_scope='retained higher-order Coriolis mixing in one fixed C contact gauge; effective dipole and other rotational sectors held fixed',
                upper_hamiltonian_orders_cm=[encoded(v) for v in hh],upper_eigenvectors=encoded(vu),
                lower_eigenvectors=encoded(vl),lower_energies_cm=el.tolist(),upper_energies_cm=eu.tolist(),
                moment_orders_debye=[encoded(v) for v in m],frequencies_cm=(eu-el[0]).tolist(),
                line_strengths_D2=(abs(sum(m)[0])**2).tolist())
            target=out/f'J{ju}_{label}.json';normal=out/f'J{ju}_{label}_HW.json';target.write_text(json.dumps(record,indent=2)+'\n')
            subprocess.run([sys.executable,str(Path(__file__).with_name('normalise_polyad_hw.py')),
                '--physical',str(target),'--reference',str(root/'perturbative_overtone_closure_20261121/curvilinear_vector_closed.json'),
                '--operators',str(source),'--output',str(normal)],check=True,stdout=subprocess.DEVNULL)
            for row in json.loads(normal.read_text())['rows']:
                if row['band']==3 and row['lower_level']==0 and row['rotor_level'] in (0,1):
                    if label=='full':
                        baseline=json.loads((d/'curvilinear_HW_closed.json').read_text())['rows']
                        match=next(x for x in baseline if x['band']==row['band'] and x['lower_level']==row['lower_level'] and x['rotor_level']==row['rotor_level'])
                        for key,tolerance in (('strength_D2',1e-16),('HW_factor',1e-10),('frequency_cm',1e-9)):
                            if abs(row[key]-match[key])>tolerance:raise ValueError(('full-case baseline mismatch',ju,key,row[key],match[key]))
                    rows.append(dict(row,variant=label))
        print('H31_ABLATION_COMPLETE_J',ju,flush=True)
    report=dict(host=host,method='tagged existing canonical second-order Hamiltonian contraction; fixed retained C gauge',
        scope='retained H31 mixing-channel ablation; effective dipole and external dressing fixed',
        variants=['full','off','induced_only'],upper_vibrational_parents=4,resonant_vibrational_parents=3,
        stretchings='perturbative',new_electronic_jobs=0,new_full_external_closure_calculations=0,tagged_first_order_components=True,
        H31_induced_tag='H30-H21 cross response, including the internal nonresonant-parent contact',
        preserved_higher_rotational_tag='H21-H12 cross response',
        operator_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),audits=audits,rows=rows)
    (out/'ablation_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps([r for r in rows if r['upper_J']==1],indent=2))

if __name__=='__main__':main()
