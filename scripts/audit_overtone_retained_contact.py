"""Fixed-P coordinate-gauge and internal-contact audit; saved matrices only."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.normal_polyad_hw import retained_coordinate_unitary,reduce_retained_taylor_orders
from matrix_pdvci.effective import retained_unitary_property_orders


def array(r):return np.asarray(r['real'])+1j*np.asarray(r['imag'])
def encoded(x):return dict(real=x.real.tolist(),imag=x.imag.tolist())


def common_waves(saved,union,widths,rotations):
    rows=np.asarray(saved['occupations']);lookup={tuple(r):i for i,r in enumerate(union)}
    out=[]
    for endpoint,width,t in zip(('lower','upper'),widths,rotations):
        x=saved[endpoint+'_first'];parents=x.shape[1]//width
        value=x.reshape(len(rows),width,parents,width)
        if width>1:value=np.einsum('ab,sbpc,dc->sapd',t,value,t.conj())
        expanded=np.zeros((len(union),width,parents,width),complex)
        expanded[[lookup[tuple(row)] for row in rows]]=value
        out.append(expanded.reshape(len(union)*width,parents*width))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--physical-only',action='store_true')
    a=p.parse_args();host=require_compute_host();root=a.directory
    coord=np.load(root/'coordinate_contact.npz');reports={}
    partition=next((p for p in (root/'retained_partition.json',root.parent/'retained_partition.json',root.parent.parent/'retained_partition.json') if p.exists()),None)
    parent_blocks=json.loads(partition.read_text())['upper_parent_blocks'] if partition else [[0],[1],[2,3]]
    if sorted(i for b in parent_blocks for i in b)!=list(range(4)):
        raise ValueError('resonance partition must cover exactly the unchanged four vibrational parents')
    largest_parent_block=max(map(len,parent_blocks))
    for kind in (('physical',) if a.physical_only else ('physical','vector')):
        records=[json.loads((root/f'{c}_{kind}.json').read_text()) for c in ('rectilinear','curvilinear')]
        waves=[np.load(root/f'{c}_{kind}.waves.npz') for c in ('rectilinear','curvilinear')]
        union=np.array(sorted(set(map(tuple,waves[0]['occupations']))|set(map(tuple,waves[1]['occupations']))|set(map(tuple,coord['occupations']))))
        lookup={tuple(r):i for i,r in enumerate(union)}
        widths=tuple(waves[0][endpoint+'_rotation'].shape[0] for endpoint in ('lower','upper'))
        rotations=tuple(waves[0][endpoint+'_rotation'].conj().T@waves[1][endpoint+'_rotation'] for endpoint in ('lower','upper'))
        xy=[common_waves(w,union,widths,rot) for w,rot in zip(waves,(tuple(np.eye(n) for n in widths),rotations))]
        hs=[];ds=[];ls=[]
        for rec,rot in zip(records,(tuple(np.eye(n) for n in widths),rotations)):
            left=rot[0];right=np.kron(np.eye(4),rot[1])
            hs.append(tuple(right@array(h)@right.conj().T for h in rec['upper_hamiltonian_orders_cm']))
            ds.append(tuple(left@array(d)@right.conj().T for d in rec['retained_moment_orders_debye']))
            ls.append(tuple(left@array(h)@left.conj().T for h in rec['lower_hamiltonian_orders_cm']))
        unitaries=[];unitarity=[];first_wave_errors=[]
        for endpoint,(parent_ids,nr) in enumerate(((np.array([0]),widths[0]),(np.arange(1,5),widths[1]))):
            selected_parents=coord['parents'][parent_ids]
            s=np.zeros((len(union),len(parent_ids)),complex)
            for row,value in zip(coord['occupations'],coord['first_columns'][:,parent_ids]):s[lookup[tuple(row)]]=value
            s=np.kron(s,np.eye(nr))
            mats=[np.kron(coord[name][np.ix_(parent_ids,parent_ids)],np.eye(nr))
                  for name in ('first_projected','second_projected','first_squared_projected')]
            x,y=xy[0][endpoint],xy[1][endpoint]
            w=retained_coordinate_unitary(*mats,s,x,y)
            errors=[]
            for degree in range(3):
                test=sum(w[i].conj().T@w[degree-i] for i in range(degree+1))
                if degree==0:test-=np.eye(len(w[0]))
                errors.append(float(np.max(abs(test))))
            unitarity.append(errors)
            q_s=s.copy()
            for row in selected_parents:
                i=lookup[tuple(row)];q_s[nr*i:nr*(i+1)]=0
            first_wave_errors.append(float(np.max(abs(y-x+q_s))))
            unitaries.append(w)
        print(kind,'UNITARITY',unitarity,'FIRST_WAVE_COVARIANCE',first_wave_errors,flush=True)
        # Transport R into the declared C contact gauge in the common R rotor basis.
        hp=retained_unitary_property_orders(hs[0],unitaries[1],unitaries[1])
        lp=retained_unitary_property_orders(ls[0],unitaries[0],unitaries[0])
        dp=retained_unitary_property_orders(ds[0],*unitaries)
        comparison=dict(H=[float(np.max(abs(x-y))) for x,y in zip(hp,hs[1])],
            lower_H=[float(np.max(abs(x-y))) for x,y in zip(lp,ls[1])],
            D=[float(np.max(abs(x-y))) for x,y in zip(dp,ds[1])])
        print(kind,'COVARIANCE',comparison,flush=True)
        finals=[]
        for chart,l,h,d in (('rectilinear',lp,hp,dp),('curvilinear',ls[1],hs[1],ds[1])):
            nr=widths[1]
            upper_blocks=tuple(tuple(k for i in block for k in range(i*nr,(i+1)*nr)) for block in parent_blocks)
            low,high,moment=reduce_retained_taylor_orders(l,h,d,(tuple(range(widths[0])),),upper_blocks)
            el,vl=eigh(sum(low));eu,vu=eigh(sum(high))
            m=tuple(vl.conj().T@v@vu for v in moment)
            source=records[0 if chart=='rectilinear' else 1]
            final=dict(source,method='order-two perturbative contact; coordinate-transported fixed four-parent P',
                contact_gauge='C half-density gauge, both endpoints transported through order two; common R rotor basis',
                endpoint_rotations=[encoded(waves[0][endpoint+'_rotation']) for endpoint in ('lower','upper')],
                internal_blocks=upper_blocks,upper_parent_blocks=parent_blocks,
                retained_contact_complete=True,coordinate_gauge_transport_complete=True,
                lower_hamiltonian_orders_cm=[encoded(v) for v in low],upper_hamiltonian_orders_cm=[encoded(v) for v in high],
                retained_moment_orders_debye=[encoded(v) for v in moment],moment_orders_debye=[encoded(v) for v in m],
                lower_eigenvectors=encoded(vl),lower_energies_cm=el.tolist(),upper_energies_cm=eu.tolist(),
                upper_eigenvectors=encoded(vu),frequencies_cm=(eu-el[0]).tolist(),
                line_strengths_D2=(abs(sum(m)[0])**2).tolist(),
                zero_harmonic_overtone_moment_D=float(np.max(abs(moment[0][:,3*nr:4*nr]))),
                largest_diagonalized_block=largest_parent_block*widths[1],stretchings='perturbative',Q_diagonalized=False)
            path=root/f'{chart}_{kind}_closed.json';path.write_text(json.dumps(final,indent=2)+'\n')
            finals.append(final)
            print(chart,kind,'FINAL_STRENGTHS',final['line_strengths_D2'],flush=True)
        report=dict(host=host,unitarity_errors=unitarity,first_wave_covariance_errors=first_wave_errors,
            coordinate_covariance=comparison,upper_vibrational_parents=4,largest_diagonalized_block=largest_parent_block*widths[1],
            maximum_strength_difference_D2=float(np.max(abs(np.array(finals[0]['line_strengths_D2'])-finals[1]['line_strengths_D2']))),
            source_hashes={str(f.name):hashlib.sha256(f.read_bytes()).hexdigest() for f in root.glob('*.waves.npz')})
        reports[kind]=report
    (root/'retained_contact_audit.json').write_text(json.dumps(reports,indent=2)+'\n')

if __name__=='__main__':main()
