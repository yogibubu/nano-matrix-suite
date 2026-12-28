"""Complete parent F4 contraction along the physical quadratic minimum.

The archived Cartesian F2,F3,F4 are transformed together. The third Cartesian
jet is obtained by differentiating the exact internal inverse, not by any
new electronic point. A third response jet multiplies the eliminated F2
cross block and therefore cancels in the stationary quadratic-minimum limit.
"""
from pathlib import Path
import os,sys,json,itertools,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote tensor contraction only')
    root=ROOT/'physical_mean_bath';source=np.load(root/'source.npz');b1=source['reference_response_first'];b2=source['reference_response_second'];order=source['bath_order']
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()));path=chart.path
    part=dict(bath_order=order,explicit_indices=np.array([15,16]),fast_indices=np.arange(15),conditional_response=np.zeros((1,15,2)),conditional_response_first=np.zeros((1,15,2,4)))
    def jets(q):
        b=b1@q+.5*np.einsum('ist,s,t->i',b2,q,q);first=b1+np.einsum('ist,t->is',b2,q)
        return mean_tree_bath_jets(path,q[None],b[None],first[None],part,response_second=b2[None])
    zero=jets(np.zeros(4));x=zero['geometry_A'][0]
    parent=np.load(ROOT/'parent_cartesian_field.npz');old=parent['coordinates_angstrom'];u,_,vt=np.linalg.svd((old-old.mean(axis=0)).T@(x-x.mean(axis=0)));sign=np.eye(3);sign[-1,-1]=np.linalg.det(u@vt);R=u@sign@vt
    T=np.kron(np.eye(9),R);cm=219474.6313632;bohr=.529177210903
    F2=T.T@parent['F2']@T*cm/bohr**2
    F3=np.einsum('ijk,ia,jb,kc->abc',parent['F3'],T,T,T,optimize=True)*cm/bohr**3
    F4=np.einsum('ijkl,ia,jb,kc,ld->abcd',parent['F4'],T,T,T,T,optimize=True)*cm/bohr**4
    raw=path.cartesian_jet(np.zeros(4));old_b=path.bath_indices;permutation=np.array([np.flatnonzero(old_b==k)[0] for k in order]);ids=np.r_[np.arange(4),4+permutation]
    Dbase=raw['tangent'][:,ids];DDbase=raw['second'][:,ids[:,None],ids[None,:]]
    Hbase=Dbase.T@F2@Dbase
    Cbase=np.einsum('ijk,ia,jb,kc->abc',F3,Dbase,Dbase,Dbase,optimize=True)
    connection=np.einsum('ij,iab,jc->abc',F2,DDbase,Dbase,optimize=True);Cbase+=connection+connection.transpose(0,2,1)+connection.transpose(2,0,1)
    b1=-np.linalg.solve(Hbase[4:,4:],Hbase[4:,:4]);linear=np.eye(21);linear[4:,:4]=b1
    Clinear=np.einsum('ijk,ia,jb,kc->abc',Cbase,linear,linear,linear,optimize=True)
    b2=-np.linalg.solve(Hbase[4:,4:],Clinear[4:,:4,:4].reshape(17,16)).reshape(17,4,4)
    source_b2_difference=float(abs(b2-source['reference_response_second']).max())
    zero=jets(np.zeros(4));D=zero['first'][0,:,:4];DD=zero['second'][0,:,:4,:4]
    records=[];tensors=[]
    for h in (4e-5,2e-5):
        D3=np.stack([(jets(np.eye(4)[i]*h)['second'][0,:,:4,:4]-jets(-np.eye(4)[i]*h)['second'][0,:,:4,:4])/(2*h) for i in range(4)],axis=-1)
        D3=sum(D3.transpose(0,*[i+1 for i in p]) for p in itertools.permutations(range(3)))/6
        fourth=np.einsum('ijkl,ia,jb,kc,ld->abcd',F4,D,D,D,D,optimize=True)
        mixed=np.einsum('ijk,iab,jc,kd->abcd',F3,DD,D,D,optimize=True)
        for pair in itertools.combinations(range(4),2):
            rest=[i for i in range(4) if i not in pair];axes=list(pair)+rest
            inverse=np.argsort(axes);fourth+=mixed.transpose(*inverse)
        pairterm=np.einsum('ij,iab,jcd->abcd',F2,DD,DD,optimize=True)
        fourth+=pairterm+pairterm.transpose(0,2,1,3)+pairterm.transpose(0,2,3,1)
        thirdterm=np.einsum('ij,iabc,jd->abcd',F2,D3,D,optimize=True)
        for singled in range(4):
            axes=[i for i in range(4) if i!=singled]+[singled];fourth+=thirdterm.transpose(*np.argsort(axes))
        fourth=sum(fourth.transpose(*p) for p in itertools.permutations(range(4)))/24
        tensors.append(fourth);records.append(dict(step=h,maximum_fourth_cm=float(abs(fourth).max())))
    Ha=D.T@F2@D;expected=Hbase[:4,:4]-Hbase[:4,4:]@np.linalg.solve(Hbase[4:,4:],Hbase[4:,:4])
    cross=D.T@F2@zero['first'][0,:,4:];result=dict(steps=records,fourth_step_change_cm=float(abs(tensors[1]-tensors[0]).max()),reference_Hessian_source_difference_cm=float(abs(Ha-expected).max()),eliminated_cross_residual_cm=float(abs(cross).max()),full_parent_response_second_change_native=source_b2_difference,parent_F4_shape=list(parent['F4'].shape),new_QM=0,full_field_modes_removed=False)
    np.savez_compressed(root/'parent_minimum_quartic.npz',reference_H=expected,reference_H_full=Hbase,reference_C_full=Cbase,reference_response_first=b1,reference_response_second=b2,reference_Hbb_first=np.einsum('ijk,ka->ija',Cbase[4:,4:,:],linear[:,:4]),minimum_fourth_cm=tensors[-1],cartesian_D=D,cartesian_DD=DD,rotation=R)
    base.save(root/'parent_minimum_quartic_audit.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
