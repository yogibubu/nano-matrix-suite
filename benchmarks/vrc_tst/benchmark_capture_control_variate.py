"""Reproduce the two-level estimator on archived H2S + OH quadrature."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import qmc, t
from guide_h2s_scans_by_flux import context, sample_surface
from two_molecular_reactions import host_identity
from matrix_core import sha256_file
from matrix_kinetics.vrc_adaptive import canonical_flux_function

def load(path):
    return json.loads(path.read_text())

def student_width(reference, change=None):
    variance = reference.var(axis=0, ddof=1)/len(reference)
    if change is not None:
        variance += change.var(axis=0, ddof=1)/len(change)
    degrees = len(reference) - 1
    if change is not None:
        degrees = min(degrees, len(change) - 1)
    return t.ppf(.975,degrees)*np.sqrt(variance)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--radii',type=float,nargs='+',default=[3.82,3.85,4.005055565696432,4.5,5.])
    args=parser.parse_args()
    host=host_identity()
    root=args.root
    old_pair=root/'check_enclosure_fresh_baseline'
    new_pair=root/'check_enclosure_fresh_01'
    old_independent=root/'check_01_power13_enclosure'
    old_binding,old_model,old_path,_,_=context(root/'guarded_01',args.case,extra_radii=[3.81,3.82,3.85,3.9])
    new_binding,new_model,new_path,_,_=context(root/'guarded_enclosure_01',args.case,extra_radii=[3.81,3.82,3.85,3.9])
    pair_id=load(new_pair/'request.json')
    old_id=load(old_pair/'request.json')
    ref_id=load(old_independent/'request.json')
    for key in ('coordinate_id','power','replicates','temperatures_kelvin','channel_ids'):
        assert pair_id[key]==old_id[key]==ref_id[key], key
    assert old_id['model_sha256']==ref_id['model_sha256']==sha256_file(old_path)
    assert pair_id['model_sha256']==sha256_file(new_path)
    assert old_id['seed']==pair_id['seed']
    reps=pair_id['replicates']
    assert set(range(ref_id['seed'],ref_id['seed']+reps)).isdisjoint(range(pair_id['seed'],pair_id['seed']+reps))
    radii=pair_id['radii_angstrom']
    temps=pair_id['temperatures_kelvin']
    assert new_binding.coordinate_id==old_binding.coordinate_id==pair_id['coordinate_id']
    assert len(set(new_binding.domain_partition.channel_ids))==1
    final=new_binding.engine(new_model,potential_id=sha256_file(new_path),rotationally_invariant=True,batch_size=128)
    old=old_binding.engine(old_model,potential_id=sha256_file(old_path),rotationally_invariant=True,batch_size=128)
    sample_power=pair_id['power']
    powers=list(range(6,sample_power+1))
    report=dict(host=host,confidence=.95,relative_half_width_target=.01,
        outputs=['total SH abstraction','first S-H contact','second S-H contact'],
        temperatures_kelvin=temps, estimator='independent cached reference plus paired correction',
        reference_cache_assumed=True,configurations_recomputed_for_timing_only=True,
        archived_reference_seed=ref_id['seed'],paired_seed=pair_id['seed'],surfaces=[])
    for radius in args.radii:
        src_index=radii.index(radius)
        reference_index=ref_id['radii_angstrom'].index(radius)
        i=[round(f[0].radius_angstrom,10) for f in new_binding.surfaces].index(round(radius,10))
        j=[round(f[0].radius_angstrom,10) for f in old_binding.surfaces].index(round(radius,10))
        a=np.load(old_pair/f'surface_{src_index:02d}.npz')
        b=np.load(new_pair/f'surface_{src_index:02d}.npz')
        c=np.load(old_independent/f'surface_{reference_index:02d}.npz')
        assert np.array_equal(a['xyz'],b['xyz'])
        assert np.array_equal(a['owners'],b['owners'])
        raw, diff, ref=[],[],[]
        offset=ref_offset=0
        selected={}
        for rep in range(reps):
            points=qmc.Sobol(6,scramble=True,seed=pair_id['seed']+rep).random_base2(sample_power)
            rows,xyz,owners=sample_surface(new_binding,final,i,points)
            assert np.allclose(b['xyz'][offset:offset+len(rows)],xyz,atol=2e-10,rtol=0)
            assert np.array_equal(owners,b['owners'][offset:offset+len(rows)])
            fine=np.zeros((len(points),3,len(temps)))
            baseline=fine.copy()
            fine[rows,0]=b['contributions'][offset:offset+len(rows)]
            baseline[rows,0]=a['contributions'][offset:offset+len(rows)]
            fine[rows,owners+1]=fine[rows,0]
            baseline[rows,owners+1]=baseline[rows,0]
            raw.append([fine[:2**k].mean(axis=0) for k in powers])
            diff.append([(fine[:2**k]-baseline[:2**k]).mean(axis=0) for k in powers])
            offset+=len(rows)
            rp=qmc.Sobol(6,scramble=True,seed=ref_id['seed']+rep).random_base2(sample_power)
            rr,rx,ro=sample_surface(old_binding,old,j,rp)
            assert np.allclose(c['xyz'][ref_offset:ref_offset+len(rr)],rx,atol=2e-10,rtol=0)
            rx_flux=c['contributions'][ref_offset:ref_offset+len(rr)]
            ref.append(np.vstack([rx_flux.sum(axis=0),*(rx_flux[ro==f].sum(axis=0) for f in range(2))])/len(rp))
            ref_offset+=len(rr)
            selected[rep]=points
        raw,diff,ref=map(np.asarray,(raw,diff,ref))
        assert np.allclose(raw[:,-1,0,:],b['replicate_flux'][:,0,:],rtol=1e-12,atol=0)
        assert np.allclose(ref[:,0,:],c['replicate_flux'][:,0,:],rtol=1e-12,atol=0)
        center=raw[:,-1].mean(axis=0)
        rows=[]
        for k,p in enumerate(powers):
            estimate=ref.mean(axis=0)+diff[:,k].mean(axis=0)
            rows.append(dict(power=p, direct_width=(student_width(raw[:,k])/raw[:,k].mean(axis=0)).tolist(),
                control_width=(student_width(ref,diff[:,k])/estimate).tolist(),
                control_vs_full=((estimate-center)/center).tolist()))
        def first(mode, cells):
            return next((row['power'] for row in rows
                         if max(row[mode+'_width'][g][k] for g,k in cells)<=.01
                         and (mode=='direct' or max(abs(row['control_vs_full'][g][k]) for g,k in cells)<=.01)),None)
        cells=[(g,k) for g in range(3) for k in range(len(temps))]
        which=[(0,k) for k in range(len(temps))]
        target=dict(chemical_channel={k:first(k,which) for k in ('direct','control')},
                    chemical_channel_and_contact_facets={k:first(k,cells) for k in ('direct','control')},
                    per_temperature=[{k:first(k,[(0,t_index)]) for k in ('direct','control')} for t_index in range(len(temps))])
        native=canonical_flux_function(final,new_binding.surfaces[i],temps)
        native(selected[0][:64])
        times={}
        powers_timed={p for value in (target['chemical_channel'],target['chemical_channel_and_contact_facets'],*target['per_temperature']) for p in value.values() if p is not None}
        for p in sorted(powers_timed|{sample_power}):
            start=perf_counter()
            for rep in range(reps):
                weights=native(selected[rep][:2**p])
                if p==sample_power:
                    assert np.allclose(weights.mean(axis=0),raw[rep,-1,0],atol=1e-19,rtol=1e-8)
            times[p]=perf_counter()-start
        result=dict(radius_angstrom=radius,sample_powers=target,all_prefixes=rows,
            seconds_for_updated_field=times,confidence_floor_from_reference=(student_width(ref)/center).tolist(),
            paired_difference_to_direct_variance=(diff[:,-1].var(axis=0,ddof=1)/raw[:,-1].var(axis=0,ddof=1)).tolist())
        report['surfaces'].append(result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('all_prefixes',)}),flush=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
