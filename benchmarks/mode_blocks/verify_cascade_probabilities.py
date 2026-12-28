"""Reproject saved complex dipoles over the full saved cascade state catalog.

No electronic work, missing-property inference, or cascade propagation. Complete
acquired downward columns are compared; unresolved sources remain explicit.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, eye, lil_matrix
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from matrix_trinity.curvilinear_vpt2 import _maximum_overlap_assignment
from matrix_trinity.mode_blocks import VibrationalModePartition
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2


def load_acquired(directory, reference):
    identity=str(reference['identity']);energies=reference['energies_cm'];acquired={}
    packed=directory/'acquired_rates.npz'
    if packed.exists():
        with np.load(packed) as z:
            if str(z['identity'])!=identity:raise ValueError('packed rate identity mismatch')
            for source,lo,hi in zip(z['sources'],z['source_offsets'][:-1],z['source_offsets'][1:]):
                lower=z['lower'][lo:hi].copy();rates=z['rates_s_inverse'][:,lo:hi].copy()
                np.testing.assert_array_equal(np.sort(lower),np.flatnonzero(energies<energies[int(source)]))
                acquired[int(source)]=(lower,rates)
        return acquired,[packed]
    paths=list((directory/'results/q3').glob('source_*.npz'))
    paths+=list((directory/'diagnostics/native_td_trial').rglob('resolved_source.npz'))
    used=[]
    for path in sorted(paths):
        with np.load(path) as a:
            if 'coordinate_id' in a.files:
                report=path.with_name('report.json')
                if str(a['coordinate_id'])!=identity or not report.exists() or json.loads(report.read_text()).get('status')!='passed':continue
            source=int(a['source']);lower=a['lower'].copy();rates=a['rates'].copy()
        np.testing.assert_array_equal(np.sort(lower),np.flatnonzero(energies<energies[source]))
        if source in acquired:
            np.testing.assert_array_equal(acquired[source][0],lower)
            np.testing.assert_allclose(acquired[source][1],rates,rtol=3e-9,atol=2e-10)
        acquired[source]=(lower,rates);used.append(path)
    return acquired,used


def load_bare_properties(directory,reference):
    """Read complete columns, checking duplicates; NaN always means unknown."""
    n=len(reference['states']);identity=str(reference['identity'])
    values=np.full((6,n,n),np.nan);used=[];cache_columns=0;maximum_duplicate=0.
    packed=directory/'bare_properties.npz'
    if packed.exists():
        with np.load(packed) as z:
            if str(z['identity'])!=identity:raise ValueError('packed property identity mismatch')
            pairs=z['pairs'];v=z['amplitudes_au']
            values[:,pairs[:,0],pairs[:,1]]=v.T
            values[:,pairs[:,1],pairs[:,0]]=v.T
        return values,[packed],dict(compact_archive=True,known_canonical_pairs=len(pairs))
    archive=directory/'results/q3/joint_bare.npz'
    with np.load(archive) as a:
        pairs=a['pairs'];joint=a['orders'].sum(axis=1)
        if np.max(abs(np.imag(joint)))>1e-13:raise ValueError('real field required by this finite molecular audit')
        values[:,pairs[:,1],pairs[:,0]]=joint.real.T
        values[:,pairs[:,0],pairs[:,1]]=joint.real.T
    used.append(archive)
    for root in sorted({p.parents[2] for p in (directory/'diagnostics/native_td_trial').rglob('column_*.npz')}):
        packets=list(root.glob('native_packet.npz'))+list(root.glob('source_*/native_packet.npz'))
        kept=None
        for packet in packets:
            with np.load(packet) as a:
                if str(a['coordinate_id'])==identity and 'global_indices' in a.files:
                    kept=a['global_indices'].copy();break
        if kept is None:continue
        for path in sorted((root/'columns').glob('*/column_*.npz')):
            with np.load(path) as a:
                if str(a['identity'])!=path.parent.name:raise ValueError('cache digest mismatch')
                column=a['values'];completed=int(a['completed'])
                if len(column)!=len(kept) or completed!=len(kept):continue
                if np.max(abs(column.imag))>1e-13:raise ValueError('complex bare cache needs a complex-valued audit')
                source=int(kept[int(path.stem.split('_')[1])]);column=column.real.T
            old=values[:,kept,source];present=np.isfinite(old)
            if np.any(present):
                discrepancy=float(np.max(abs(old[present]-column[present])))
                maximum_duplicate=max(maximum_duplicate,discrepancy)
                if discrepancy>2e-10:raise ValueError(f'inconsistent bare column {path}: {discrepancy}')
            values[:,kept,source]=column;values[:,source,kept]=column
            cache_columns+=1;used.append(path)
    print('bare cache',cache_columns,'columns; known canonical pairs',int(np.sum(np.isfinite(values[0]))),flush=True)
    return values,used,dict(restored_columns=cache_columns,duplicate_max_error_au=maximum_duplicate)


def model_columns(reference, partition, *, bridge_ratio=None, harmonic_quadratic=None):
    states=reference['states'];energies=reference['energies_cm'].copy();n=len(states)
    labels=np.empty(partition.mode_count,int)
    for label,modes in enumerate(partition.blocks):labels[list(modes)]=label
    origin=float(reference['zero_point_cm']-reference['frequencies_cm'].sum()/2)
    columns=lil_matrix(eye(n,dtype=complex));removed=[];retained_bridges=[]
    q=np.zeros(partition.mode_count) if harmonic_quadratic is None else harmonic_quadratic
    shift=np.sum(states[:,partition.harmonic_modes]*(states[:,partition.harmonic_modes]-1)*q[list(partition.harmonic_modes)],axis=1)
    energies-=shift
    for k in range(int(reference['block_count'])):
        ix=reference[f'indices_{k}'];h=reference[f'h_{k}'].copy();old=reference[f'c_{k}']
        h-=np.diag(shift[ix])
        for a,b in np.argwhere(np.tril(abs(h),-1)>0):
            changed=np.flatnonzero(states[ix[a]]!=states[ix[b]])
            if len(set(labels[changed]))<=1:continue
            v=abs(h[a,b]);gap=abs(h[a,a]-h[b,b]);ratio=float(v/max(gap,1e-6))
            if bridge_ratio is not None and ratio>=bridge_ratio:
                retained_bridges.append((int(ix[a]),int(ix[b]),float(v),ratio))
            else:
                removed.append((int(ix[a]),int(ix[b]),float(v),ratio));h[a,b]=h[b,a]=0
        eigenvalues,vectors=np.linalg.eigh(h)
        overlap=old.conj().T@vectors
        assignment=np.asarray(_maximum_overlap_assignment(abs(overlap)**2),int)
        vectors=vectors[:,assignment].astype(complex)
        phase=np.diag(old.conj().T@vectors)
        vectors*=np.exp(-1j*np.angle(phase))[None,:]
        columns[np.ix_(ix,ix)]=vectors;energies[ix]=eigenvalues[assignment]-origin
    columns=columns.tocsc();columns.data[abs(columns.data)<1e-12]=0;columns.eliminate_zeros()
    return columns,energies,dict(omitted_edges=len(removed),retained_bridges=len(retained_bridges),
        maximum_omitted_coupling_cm=max((x[2] for x in removed),default=0.),
        maximum_energy_error_cm=float(max(abs(energies-reference['energies_cm']))),
        bridge_ratio=bridge_ratio),removed,retained_bridges


def reference_columns(reference, coefficient_norm_tolerance=0.):
    """Assemble saved roots with an optional cumulative coefficient budget."""
    if not np.isfinite(coefficient_norm_tolerance) or not 0<=coefficient_norm_tolerance<1:
        raise ValueError('Finite coefficient norm tolerance in [0,1) required')
    n=len(reference['states']);covered=np.zeros(n,bool);blocks=[]
    for k in range(int(reference['block_count'])):
        ix=np.asarray(reference[f'indices_{k}'])
        if (ix.ndim!=1 or ix.dtype.kind not in 'iu' or np.any(ix<0) or np.any(ix>=n)
                or len(np.unique(ix))!=len(ix) or np.any(covered[ix])):
            return _compact_legacy_columns(reference,coefficient_norm_tolerance)
        covered[ix]=True;blocks.append((k,ix))
    identity=np.flatnonzero(~covered)
    rows=[identity];cols=[identity];values=[np.ones(len(identity),complex)]
    for k,ix in blocks:
        block=np.asarray(reference[f'c_{k}'],dtype=complex)
        if block.shape!=(len(ix),len(ix)):
            return _compact_legacy_columns(reference,coefficient_norm_tolerance)
        # The predecessor zeroes abs(c)<1e-12 after assigning whole blocks.
        # Missing diagonal entries in a block must override the identity too.
        if coefficient_norm_tolerance:
            from matrix_trinity.coherent_state_support import compact_root_columns
            compact,_=compact_root_columns(block,coefficient_norm_tolerance)
            compact=compact.tocoo();r,c=compact.row,compact.col;data=compact.data
        else:
            r,c=np.nonzero(~(abs(block)<1e-12));data=block[r,c]
        rows.append(ix[r]);cols.append(ix[c]);values.append(data)
    result=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsc()
    result.eliminate_zeros()
    return result


def _compact_legacy_columns(reference, tolerance):
    result=_reference_columns_legacy(reference)
    if tolerance:
        from matrix_trinity.coherent_state_support import compact_root_columns
        result,_=compact_root_columns(result,tolerance)
    return result


def _reference_columns_legacy(reference):
    """Preserve assignment semantics for overlapping or noncanonical blocks."""
    n=len(reference['states']);columns=lil_matrix(eye(n,dtype=complex))
    for k in range(int(reference['block_count'])):
        ix=reference[f'indices_{k}'];columns[np.ix_(ix,ix)]=reference[f'c_{k}']
    columns=columns.tocsc();columns.data[abs(columns.data)<1e-12]=0;columns.eliminate_zeros()
    return columns


def evaluate(columns,energies,bare,acquired):
    n=len(energies);support=abs(columns).astype(bool).astype(int)
    finite=np.isfinite(bare[0]);values=np.nan_to_num(bare,nan=0.,copy=True)
    rates_out={};missing=[];rows=[];max_rate_error=0.
    for count,(source,(old_lower,old_rates)) in enumerate(sorted(acquired.items())):
        source_col=columns[:,source];ids=source_col.indices;weights=source_col.data
        available=np.all(finite[:,ids],axis=1)
        known=np.asarray(support.T@(~available).astype(int)).ravel()==0
        lower=np.flatnonzero(energies<energies[source])
        bad=lower[~known[lower]]
        if len(bad):missing.extend((source,int(i)) for i in bad)
        if len(bad):continue
        amplitudes=np.empty((n,6),complex)
        for component in range(6):
            amplitudes[:,component]=columns.conj().T@(values[component][:,ids]@weights)
        gaps=energies[source]-energies[lower]
        rates=EINSTEIN_PER_CM3_AU2*gaps[None,:]**3*np.sum(abs(amplitudes[lower].reshape(-1,2,3))**2,axis=2).T
        rates_out[source]=(lower,rates)
        reference=np.zeros((2,n));reference[:,old_lower]=old_rates
        actual=np.zeros((2,n));actual[:,lower]=rates
        denom=reference.sum(axis=1);new_total=actual.sum(axis=1)
        l1=np.sum(abs(actual-reference),axis=1)/np.maximum(denom,1e-300)
        branch=np.sum(abs(actual/np.maximum(new_total[:,None],1e-300)-reference/np.maximum(denom[:,None],1e-300)),axis=1)
        absolute=float(max(abs(actual-reference).ravel()));max_rate_error=max(max_rate_error,absolute)
        rows.append(dict(source=source,reference_total_s_inverse=denom.tolist(),total_rate_relative_change=(new_total/denom-1).tolist(),
                         relative_rate_L1=l1.tolist(),branching_L1=branch.tolist(),new_downward_channels=int(np.sum(~np.isin(lower,old_lower)))))
        if count%50==0:print('rate columns',count+1,'/',len(acquired),flush=True)
    report=dict(verified_sources=len(rows),missing_transition_rows=len(missing),maximum_absolute_rate_error_s_inverse=max_rate_error,
        maximum_rate_L1=np.max([x['relative_rate_L1'] for x in rows],axis=0).tolist() if rows else None,
        maximum_branching_L1=np.max([x['branching_L1'] for x in rows],axis=0).tolist() if rows else None,
        source_rows=rows,missing_examples=missing[:20])
    return report,rates_out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--partition',type=Path,required=True)
    p.add_argument('--occupation-diagonal',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bridge-ratios',type=float,nargs='*',default=[])
    p.add_argument('--compact-inputs-output',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);start=perf_counter()
    z=np.load(a.inputs/'reference.npz');partition=VibrationalModePartition(**json.loads(a.partition.read_text())['partition'])
    acquired,source_paths=load_acquired(a.inputs,z)
    assert len(acquired)==306 and sum(len(x[0]) for x in acquired.values())==275795
    q=np.load(a.occupation_diagonal);states=z['states']
    predicted=states@q['linear_cm']+np.einsum('ni,ij,nj->n',states,q['quadratic_cm'],states)
    np.testing.assert_allclose(predicted,z['deperturbed_cm'],atol=1e-8,rtol=0)
    bare,property_paths,property_info=load_bare_properties(a.inputs,z)
    if a.compact_inputs_output is not None:
        destination=a.compact_inputs_output;destination.mkdir(parents=True,exist_ok=True)
        for name in ('reference.npz','inputs/field.npz','inputs/dipole.npz','results/q3/preparation.json'):
            target=destination/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(a.inputs/name,target)
        pairs=np.argwhere(np.triu(np.isfinite(bare[0])))
        np.savez_compressed(destination/'bare_properties.npz',identity=z['identity'],pairs=pairs,amplitudes_au=bare[:,pairs[:,0],pairs[:,1]].T)
        sources=np.array(sorted(acquired))
        np.savez_compressed(destination/'acquired_rates.npz',identity=z['identity'],sources=sources,
            source_offsets=np.r_[0,np.cumsum([len(acquired[s][0]) for s in sources])],
            lower=np.concatenate([acquired[s][0] for s in sources]),rates_s_inverse=np.concatenate([acquired[s][1] for s in sources],axis=1))
        provenance=dict(original_json_sha256=str(z['original_json_sha256']),input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths+property_paths})
        (destination/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    baseline,baseline_rates=evaluate(reference_columns(z),z['energies_cm'],bare,acquired)
    (a.output/'reference_property_replay.json').write_text(json.dumps(baseline,indent=2)+'\n')
    print('reference replay',baseline['verified_sources'],'missing',baseline['missing_transition_rows'],'maxrate',baseline['maximum_absolute_rate_error_s_inverse'],flush=True)
    if baseline['missing_transition_rows'] or max(baseline['maximum_rate_L1'])>3e-9:
        raise ValueError('saved complex-property replay does not reproduce the reference columns')
    reports={}
    for ratio in [None,*a.bridge_ratios]:
        name='separated' if ratio is None else f'bridges_{ratio:g}'
        t=perf_counter();columns,energies,mechanics,removed,bridges=model_columns(z,partition,bridge_ratio=ratio,harmonic_quadratic=np.diag(q['quadratic_cm']))
        probabilities,rates=evaluate(columns,energies,bare,acquired)
        reports[name]=dict(mechanics=mechanics,probabilities=probabilities,seconds=perf_counter()-t)
        np.savez_compressed(a.output/f'{name}.npz',energies_cm=energies,sources=np.array(sorted(rates)),
            source_offsets=np.r_[0,np.cumsum([len(rates[s][0]) for s in sorted(rates)])],
            lower=np.concatenate([rates[s][0] for s in sorted(rates)]) if rates else np.array([],int),
            rates_s_inverse=np.concatenate([rates[s][1] for s in sorted(rates)],axis=1) if rates else np.empty((2,0)),
            omitted_edges=np.asarray(removed),retained_bridges=np.asarray(bridges))
        print(name,mechanics,'verified',probabilities['verified_sources'],'missing',probabilities['missing_transition_rows'],'maxbranch',probabilities['maximum_branching_L1'],flush=True)
        (a.output/f'{name}.json').write_text(json.dumps(reports[name],indent=2)+'\n')
    paths=[a.inputs/'reference.npz',a.partition,a.occupation_diagonal,Path(__file__),*source_paths,*property_paths]
    manifest=dict(states=len(states),acquired_sources=len(acquired),acquired_downward_pairs=sum(len(x[0]) for x in acquired.values()),
        property_cache=property_info,diagonal_full_catalog_max_error_cm=float(max(abs(predicted-z['deperturbed_cm']))),
        seconds=perf_counter()-start,cascade_propagation_restarted=False,new_electronic_jobs=0,
        scope='All acquired downward columns on the full 3507-state catalog; no replacement for the missing reference outside the accepted resolved prefix',
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
