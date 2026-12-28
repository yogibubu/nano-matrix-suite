"""Same-wavefunction DMS representation check; no new electronic points.

The PES and kinetic operators are unchanged. The independently fitted
rectilinear DMS is evaluated through the exact common-geometry map and
compared with the native cubic curvilinear DMS. Both pass local dipole
checks; a large spectral difference exposes model uncertainty, not solver
or coordinate noninvariance.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_field import ResidentFluoroethyleneField
from rovib_block_sampling import sample_block_marginals
from matrix_trinity import ContractedQuadratureBlock
from reduce_fluoroethylene_operators import OPERATORS,BASIS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--power',type=int,default=16)
    p.add_argument('--seed',type=int,default=801)
    a=p.parse_args();host=require_compute_host();driver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    root=a.campaign.resolve();a.output.mkdir(parents=True,exist_ok=True);saved=np.load(a.raw)
    meta=json.loads(a.raw.with_suffix('.json').read_text());source_meta=meta['source_candidate_metadata']
    if source_meta['chart']!='curvilinear':raise ValueError('curvilinear source basis required')
    label=source_meta['field_label'];dipole_label='rectilinear_fit_derivative_only'
    check=json.loads((root/'field_validation.json').read_text())['fields'][dipole_label]
    if check['maxima']['dipole_D']>2e-4:raise ValueError('locally qualified alternative DMS required')
    primary=ResidentFluoroethyleneField(root,label,'curvilinear')
    alternative=ResidentFluoroethyleneField(root,dipole_label,'rectilinear')
    blocks=[]
    for b,detail in enumerate(source_meta['block_details']):
        key=hashlib.sha256(json.dumps(detail['identity'],sort_keys=True).encode()).hexdigest()
        data=np.load(root/'correlated_block_cache'/'curvilinear'/f'block_{b}_{key[:12]}.npz')
        blocks.append(ContractedQuadratureBlock(data['coordinates'],data['values'],data['derivatives']))
    rows=saved['product_configurations'];u=saved['precontraction_coefficients'];order=np.array(source_meta['mode_order'])
    chars=saved['reference_characters'];row_chars=np.prod(np.column_stack([
        np.array(detail['characters'])[rows[:,b]] for b,detail in enumerate(source_meta['block_details'])]),axis=1)
    pieces=[]
    for char in (1,-1):
        ii=np.flatnonzero(row_chars==char);jj=np.flatnonzero(chars==char)
        if np.any(u[np.ix_(np.flatnonzero(row_chars!=char),jj)]!=0):raise ValueError('exact reference symmetry supports required')
        pieces.append((ii,jj,np.ascontiguousarray(u[np.ix_(ii,jj)])))
    ids,prob=sample_block_marginals(blocks,rows,np.sum(abs(u[:,:32])**2,axis=1),a.power,a.seed,antithetic=True)
    delta=np.zeros((3,u.shape[1],u.shape[1]))
    for start in range(0,len(ids),256):
        stop=min(len(ids),start+256);indices=ids[start:stop];product=np.ones((len(indices),len(rows)))
        for b,block in enumerate(blocks):product*=block.values[indices[:,b,None],rows[None,:,b]]
        product/=np.sqrt(len(ids)*prob[start:stop,None]);values=np.zeros((len(indices),u.shape[1]))
        for ii,jj,matrix in pieces:values[:,jj]=product[:,ii]@matrix
        q=np.concatenate([block.coordinates[indices[:,b]] for b,block in enumerate(blocks)],axis=1)
        original=np.empty_like(q);original[:,order]=q
        s,_=primary.geometry.valence(original);x,_=primary.geometry.embedded(s)
        qr=(x-primary.geometry.origin).reshape(len(x),18)@primary.geometry.left.T
        difference=alternative.dipole(qr)-primary.dipole(original)
        for axis in range(3):delta[axis]+=values.T@(difference[:,axis,None]*values)
    pair=chars[:,None]*chars[None,:];removed=[]
    for axis,character in enumerate((1,1,-1)):
        removed.append(float(np.max(abs(delta[axis][pair!=character]),initial=0)));delta[axis]*=pair==character
    output={key:saved[key] for key in OPERATORS+BASIS};output['dipole_debye']=saved['dipole_debye']+delta
    signature=hashlib.sha256((root/f'field_{label}.npz').read_bytes()+(root/f'field_{dipole_label}.npz').read_bytes()+(root/'reference.json').read_bytes()).hexdigest()
    output['field_sha256']=signature;name=f'CH2CHF_DMSrectilinear_p{a.power}_s{a.seed}'
    path=a.output/(name+'_raw.npz')
    if path.exists():raise ValueError('preserve completed DMS comparison')
    np.savez_compressed(path,**output)
    record=dict(meta);record.update(host=host,field_sha256=signature,dipole_field_label=dipole_label,
        driver_sha256=driver,primary_raw_sha256=hashlib.sha256(a.raw.read_bytes()).hexdigest(),
        samples=len(ids),power=a.power,seed=a.seed,property_only_quadrature=True,
        dipole_source_field_sha256=check['field_sha256'],symmetry_removed_D=removed,scope=__doc__)
    path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    print('DMS MODEL CHECK',name,'maximum reference-matrix change D',float(np.max(abs(delta))),flush=True)


if __name__=='__main__':main()
