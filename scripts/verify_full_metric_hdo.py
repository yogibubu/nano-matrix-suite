"""Verify the general producer against preserved HDO grid checkpoints."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import time
import numpy as np
from full_metric_benchmark_common import (require_compute_host, lobatto, cut_modals, product_configurations)
from matrix_trinity import ContractedQuadratureBlock, RovibPointField, ContractedProductRule, FullMetricWeakForm
from matrix_rovib import coupled_contracted_rovibrational_lines


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--products',action='store_true')
    p.add_argument('--outer-checkpoint',action='store_true')
    a=p.parse_args()
    if a.outer_checkpoint and a.products:
        p.error('run the outer checkpoint and independent middle-box products in separate output directories')
    host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('preserved_hdo_reference',a.campaign/'hdo_full_metric_reference.py')
    ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    field=json.loads((a.campaign/'fitted_fields.json').read_text())['fields']['fine']
    coordinate_id='HDO:full-metric:internal:preserved-reference'
    def evaluator(s):
        g,ell,v,dip,_=ref.geometry_fields(s,field)
        return RovibPointField(g,ell,v,dip,coordinate_id,'revDSDPBEP86D3/3F12-; same fitted PES/DMS as preserved HDO reference')
    n,domain,count=(48,'outer',80) if a.outer_checkpoint else (36,'middle',64)
    key=f'fine_{domain}_g{n}_v{count}';cache=np.load(a.campaign/'full_metric_reference'/f'{key}.npz')
    grid=ref.Grid(n,domain,field);u=grid.expand(cache['waves'])
    derivatives=np.stack([ref.axis_apply(grid.b[i],u,i).reshape(-1,count) for i in range(3)],axis=1)
    block=ContractedQuadratureBlock(grid.s.reshape(-1,3),u.reshape(-1,count),derivatives)
    rule=ContractedProductRule((block,),np.arange(count)[:,None],evaluator,coordinate_id=coordinate_id,
        batch_size=512,maximum_workspace_bytes=4*1024**3)
    start=time.monotonic();op=FullMetricWeakForm(rule);raw=op.project();states=op.solve(count)
    old=cache['energies'];errors=dict(
        hamiltonian_cm=float(np.max(abs(raw['hamiltonian_cm']-np.diag(old)))),
        coriolis_cm=float(np.max(abs(raw['coriolis_cm']-cache['c']))),
        rotational_cm=float(np.max(abs(raw['rotational_cm']-cache['r']))),
        dipole_D=float(np.max(abs(raw['dipole_debye']-cache['dipole']))),
        first8_origins_cm=float(np.max(abs(states.energies_cm[:8]-(old-old[0])[:8]))))
    new=coupled_contracted_rovibrational_lines(states,0,1,upper_vibrations=(1,2,3,4))
    old_lines=json.loads((a.campaign/'full_metric_reference'/f'{key}_c{count}_lines.json').read_text())['lines']
    differences=[]
    for line in old_lines:
        if line['lower_J']!=0:continue
        other=next(r for r in new.lines if r['upper_vibration']==line['vib_root'] and r['lower_level']==line['lower_level'] and r['upper_level']==line['upper_level'])
        differences.append(dict(upper_vibration=line['vib_root'],upper_level=line['upper_level'],
            frequency_error_cm=other['frequency_cm']-line['frequency_cm'],
            relative_strength_error=other['strength_D2']/line['strength_D2']-1))
    passed=max(errors.values())<2e-6 and max(abs(r['relative_strength_error']) for r in differences)<1e-7
    report=dict(host=host,source_reference=key,comparison='reused preserved grid eigenstates; independently reassembled full weak-form operator and LOCK lines',
        errors=errors,line_differences=differences,passed=passed,seconds=time.monotonic()-start,
        field_sha256=hashlib.sha256((a.campaign/'fitted_fields.json').read_bytes()).hexdigest(),products=[])
    output=a.output/'hdo_full_metric_producer.json';output.write_text(json.dumps(report,indent=2)+'\n')
    print('CHECKPOINT',errors,'PASSED',passed,flush=True)
    if not passed:raise SystemExit('Preserved HDO reference was not reproduced')
    if not a.products:return
    axes=[lobatto(36,b) for b in ref.DOMAINS['middle']]
    blocks,reference,reference_matrix=cut_modals(axes,np.array(field['reference_internal']),evaluator,16)
    for total in (8,10,12):
        dest=a.output/f'hdo_product_N{total}.json'
        if dest.exists():
            report['products'].append(json.loads(dest.read_text()));print('RESUME',dest.name,flush=True);continue
        rows=product_configurations([16]*3,total);start=time.monotonic()
        prod_rule=ContractedProductRule(blocks,rows,evaluator,coordinate_id=coordinate_id,batch_size=256,
            maximum_workspace_bytes=8*1024**3)
        producer=FullMetricWeakForm(prod_rule,reference_hamiltonian=reference_matrix(rows),reference_field=reference)
        result=producer.solve(64)
        lines=coupled_contracted_rovibrational_lines(result,0,1,upper_vibrations=(1,2,3,4))
        row=dict(total_quanta=total,basis_count=len(rows),seconds=time.monotonic()-start,
            origins_cm=result.energies_cm[:8].tolist(),first8_origin_errors_cm=(result.energies_cm[:8]-(old-old[0])[:8]).tolist(),
            diagnostics=result.diagnostics,lines=list(lines.lines))
        np.savez_compressed(dest.with_suffix('.npz'),energies=result.energies_cm,coefficients=result.coefficients,
            coriolis=result.coriolis_cm,rotational=result.rotational_cm,dipole=result.dipole_debye,configurations=rows)
        dest.write_text(json.dumps(row,indent=2)+'\n');report['products'].append(row)
        output.write_text(json.dumps(report,indent=2)+'\n');print('PRODUCT',total,len(rows),row['first8_origin_errors_cm'],flush=True)

if __name__=='__main__':main()
