"""Independently contract selected outgoing lines within a fixed pair budget."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import socket
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from diagnose_fixed_column_partners import endpoint_block, rate, subset
from exact_property_selection import ExactPropertySelection
from extend_cached_cascade import native_pair_batches
from prepare_cascade_case import load_field
from ranked_fixed_partner_operator import ranked_fixed_operators
from requalify_cascade import atomic, result_from_reference, sha
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('case','model','diagnostic','checkpoint','output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--line', action='append', nargs=2, metavar=('ROOT','NORM_LOSS'), required=True)
    p.add_argument('--maximum-pairs', type=int, default=200000)
    p.add_argument('--workers', type=int, default=24)
    a = p.parse_args()
    if socket.gethostname() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    started = monotonic()
    config = json.loads((a.checkpoint/'inputs.json').read_text())
    model = a.model/'reference.npz'
    field_path, dipole = (a.case/name for name in ('field.npz','dipole.npz'))
    ranking, terms, source_file = (a.diagnostic/name for name in
                                  ('ranking_order.npz','projector_terms.npz','column_sensitivity.npz'))
    for path in (model,field_path,dipole,ranking,terms,source_file):
        if sha(path) != config['files'][str(path.resolve())]:
            raise ValueError('Fixed physical input differs')
    ref = np.load(model)
    states = ref['states']
    e = ref['energies_cm']
    identity = str(ref['identity'])
    with np.load(source_file) as z:
        if str(z['identity']) != identity:
            raise ValueError('Reference identity differs')
        source = int(z['source'])
    def vector(root):
        ids, matrix, j = endpoint_block(ref, root)
        c = np.zeros(len(states),complex)
        c[ids] = np.where(abs(matrix[:,j])>=1e-12,matrix[:,j],0)
        return c
    ket = vector(source)
    field = load_field(a.case)
    with np.load(field_path) as z:
        if 'quartic_coverage' in z:
            field = replace(field, quartic_coverage=str(z['quartic_coverage']))
    with np.load(dipole) as z:
        d1,d2,d3 = (z[k] for k in ('D1','D2','D3_repeated_model'))
    first = np.r_[d1,d1]
    prop = SonicPropertyDerivatives(first,np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider = NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,prop,
        modalized=_modalize_sonic_field(field),support_wave_limit=np.inf,maximum_work=10**9,
        moment_cache_bytes=0,field_cache_bytes=64*1024**2,structural_cache_bytes=64*1024**2)
    with np.load(terms) as t, np.load(ranking) as r:
        operators,_ = ranked_fixed_operators(states,first,t,r,config['partners'])
    selection = ExactPropertySelection(states,provider)
    controls = []
    skipped = []
    output = dict(identity=identity,source=source,states=len(states),partners=config['partners'],
                  pair_budget=a.maximum_pairs,controls=controls,skipped=skipped,complete=False)
    left = a.maximum_pairs
    with ThreadPoolExecutor(a.workers) as pool:
        for root_raw,loss_raw in a.line:
            root,loss = int(root_raw),float(loss_raw)
            if not 0 <= root < len(states) or not e[root]<e[source] or not 0<=loss<1:
                raise ValueError('Expected a downward line and nonnegative norm loss')
            bra = vector(root)
            ki,kn = subset(ket,loss)
            bi,bn = subset(bra,loss)
            if len(ki)*len(bi)>5*a.maximum_pairs:
                skipped.append(dict(root=root,loss=loss,reason='candidate pair budget'))
                print(json.dumps(skipped[-1]),flush=True)
                continue
            pairs = np.column_stack((np.tile(ki,len(bi)),np.repeat(bi,len(ki))))
            pairs = pairs[~selection.zeros(pairs)]
            if len(pairs)>left:
                skipped.append(dict(root=root,loss=loss,pairs=len(pairs),reason='pair budget'))
                print(json.dumps(skipped[-1]),flush=True)
                continue
            left -= len(pairs)
            print(json.dumps(dict(root=root,loss=loss,pairs=len(pairs),phase='contracting')),flush=True)
            if len(pairs) and not controls:
                provider.moments(states[pairs[:1,0]],states[pairs[:1,1]])
            amp = np.zeros(6,complex)
            for pp,orders in native_pair_batches(provider,states,pairs,pool,a.workers,
                                                 completion_order=False,batch_size=64):
                amp += np.einsum('n,n,nc->c',ket[pp[:,0]],bra[pp[:,1]].conj(),orders.sum(1))
            compact = np.zeros_like(ket)
            compact[ki] = ket[ki]
            shift = np.array([bra[bi].conj()@(op@compact)[bi] for op in operators])
            frequency = float(e[source]-e[root])
            result = dict(root=root,frequency_cm=frequency,norm_loss=loss,
                source_norm=kn,target_norm=bn,pairs=len(pairs),
                rates_s_inverse=rate(frequency,amp+shift).tolist(),elapsed_s=monotonic()-started)
            controls.append(result)
            atomic(a.output,output)
            print(json.dumps(result),flush=True)
    output['complete'] = not skipped
    atomic(a.output,output)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
