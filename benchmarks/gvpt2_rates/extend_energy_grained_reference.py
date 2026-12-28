"""Extend a finite cascade support, reusing only qualified bare matrix elements.

Assigned source columns are not copied across changed polyad supports. Bare
moments may be reused when no changed direct-exclusion vertex can occur on a
contributing perturbative path (maximum total tensor degree seven).
"""
from pathlib import Path
import argparse,json,platform,time
import numpy as np
from scipy.spatial import cKDTree
from numba import njit
from threadpoolctl import threadpool_limits
from run_prepared_molecular_cascade import prepare,atomic_json
from native_selected_workspace import NativeSelectedTransitionWorkspace,initialize_native,native_task
from matrix_trinity.gvpt2_spectroscopy import _direct_polyad_exclusions


@njit(cache=True)
def reusable_pairs(pairs,states,changed,offsets,neighbors):
    keep=np.zeros(len(pairs),np.bool_)
    for k in range(len(pairs)):
        a,b=pairs[k];distance=np.abs(states[a]-states[b]).sum()
        # Outside the operator's exact rank, zero is cheap to regenerate.
        if distance>7:continue
        admissible=True
        for j in range(offsets[a],offsets[a+1]):
            vertex=changed[neighbors[j]]
            if np.abs(states[a]-vertex).sum()+np.abs(states[b]-vertex).sum()<=7:
                admissible=False;break
        keep[k]=admissible
    return keep


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('field','dipole','old-directory','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--harmonic-cutoff-cm',type=float,default=22000.);p.add_argument('--quanta',type=int,default=16)
    p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    import matrix_trinity.native_resonant_property as kernel
    if int(np.max(kernel._DEGREES))!=7:raise ValueError('perturbative path-degree reuse must be requalified for this kernel')
    a.output.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    old,field,prop,modal,_=prepare(a.field,a.dipole,17500.,14,6500,a.old_directory)
    new,newfield,newprop,newmodal,_=prepare(a.field,a.dipole,a.harmonic_cutoff_cm,a.quanta,25000,a.output)
    oldstates=np.asarray(old.states);newlookup={tuple(n):i for i,n in enumerate(new.states)}
    mapping=np.array([newlookup[tuple(n)] for n in oldstates]);oldmask=_direct_polyad_exclusions(old);newmask=_direct_polyad_exclusions(new)
    vertices=set(oldmask)|set(newmask)
    changed=np.array(sorted(n for n in vertices if set(oldmask.get(n,()))!=set(newmask.get(n,()))),dtype=int).reshape(-1,oldstates.shape[1])
    atomic_json(a.output/'extension_progress.json',dict(phase='support prepared',states=len(new.states),changed_exclusion_vertices=len(changed),seconds=time.perf_counter()-start))
    with NativeSelectedTransitionWorkspace(old,field,prop,modalized=modal,workers=2,cache_path=a.old_directory/'native_joint_moments.npz') as previous:
        pairs=np.array(list(previous.bare),int)
        if len(changed):
            lists=cKDTree(changed).query_ball_point(oldstates,7.,p=1)
            offsets=np.r_[0,np.cumsum([len(v) for v in lists])];neighbors=np.array([i for group in lists for i in group],int)
        else:offsets=np.zeros(len(oldstates)+1,int);neighbors=np.empty(0,int)
        keep=reusable_pairs(pairs,oldstates,changed,offsets,neighbors);selected=pairs[keep]
        with NativeSelectedTransitionWorkspace(new,newfield,newprop,modalized=newmodal,workers=2,cache_path=a.output/'native_joint_moments.npz') as current:
            newpairs=mapping[selected];expected=np.array([previous.bare[tuple(k)] for k in selected])
            reverse=newpairs[:,0]>newpairs[:,1];newpairs.sort(axis=1);expected[reverse]=expected[reverse].conj()
            rng=np.random.default_rng(20261026);nonzero=np.flatnonzero(np.any(expected!=0,axis=tuple(range(1,expected.ndim))))
            sample=np.unique(np.r_[np.arange(min(16,len(selected))),rng.choice(len(selected),min(64,len(selected)),replace=False),nonzero[:64]])
            initialize_native(new,newfield,newprop,newmodal);_,actual=native_task(newpairs[sample])
            error=float(np.max(abs(actual-expected[sample])))
            if not np.allclose(actual,expected[sample],rtol=2e-10,atol=2e-12):raise ArithmeticError('extended-support bare-moment qualification failed')
            for key,value in zip(newpairs,expected):
                key=tuple(map(int,key));current.bare[key]=value;current._pending_keys.add(key)
            current._dirty=True;current.save()
            report=dict(host=platform.node(),old_states=len(old.states),new_states=len(new.states),old_cached_bare_pairs=len(pairs),
                reused_bare_pairs=len(selected),changed_exclusion_vertices=len(changed),checked_pairs=len(sample),maximum_absolute_order_error_au=error,
                old_native_identity=previous.digest,new_native_identity=current.digest,seconds=time.perf_counter()-start,
                copied_assigned_source_columns=0,new_electronic_jobs=0,
                scope='Same acquired field and dipole. Occupation-remapped bare moments with unchanged local direct exclusions; all roots are reprojected in the enlarged support. The old graph is preserved.')
            atomic_json(a.output/'extension_migration.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
