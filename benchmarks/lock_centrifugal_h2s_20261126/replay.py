"""H2S tensor-to-rotor comparison with the archived standalone, remote only."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
from time import perf_counter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('reference', type=Path)
parser.add_argument('output', type=Path)
a = parser.parse_args()
if socket.getfqdn().lower() not in {'oracle.sns.it','mac-2.homenet.telecomitalia.it'}:
    raise SystemExit('Run on a verified compute host')
import numpy as np
from matrix_rovib import centrifugal_metric_vertices, centrifugal_coefficients_from_ladders, reduce_watson_a_series
from matrix_rovib.native_rotor import angular_momentum_operators
from matrix_rovib.ram import CM1_TO_MHZ
from matrix_trinity.occupation_operators import ladder_polynomial_from_qp

spec=importlib.util.spec_from_file_location('reference_centrifugal', a.reference/'centrifugal.py')
standalone=importlib.util.module_from_spec(spec); spec.loader.exec_module(standalone)
a.output.mkdir(parents=True, exist_ok=True)
identity = dict(taylor_order=6, angular_order=8,
                standalone_sha256=hashlib.sha256((a.reference/'centrifugal.py').read_bytes()).hexdigest(),
                fields={name: hashlib.sha256((a.reference/f'h2s_{name}.npz').read_bytes()).hexdigest()
                        for name in ('rectilinear','curvilinear')})
identity_path=a.output/'identity.json'
if identity_path.exists():
    if json.loads(identity_path.read_text()) != identity:
        raise ValueError('Molecular input/order identity differs from saved checkpoints')
elif list(a.output.glob('*_moments.npz')):
    prior=json.loads((a.output/'comparison.json').read_text())
    if (prior['standalone_sha256'] != identity['standalone_sha256'] or
        {r['coordinates']:r['field_sha256'] for r in prior['fields']} != identity['fields']):
        raise ValueError('Legacy molecular checkpoint identity differs')
identity_path.write_text(json.dumps(identity,indent=2)+'\n')
report=dict(host=socket.getfqdn(), taylor_order=6, angular_order=8,
            electronic_jobs=0, standalone_sha256=hashlib.sha256((a.reference/'centrifugal.py').read_bytes()).hexdigest(),fields=[])
for name in ['rectilinear','curvilinear']:
    field=a.reference/f'h2s_{name}.npz'
    omega,potential,metric,scalar=standalone.read_tensors(field)
    def ids(powers): return tuple(i for i,p in enumerate(powers) for _ in range(p))
    vertices=list(centrifugal_metric_vertices(omega,{ids(p):g for p,g in metric.items()},
                   {ids(p):u for p,u in scalar.items()},coordinate_id=name,taylor_order=6))
    potential_terms={}
    for powers,value in potential.items():
        potential_terms.setdefault(sum(powers)-2,[]).append((value,tuple(('q',i) for i in ids(powers))))
    for order,terms in potential_terms.items():
        vertices.append((order,(),ladder_polynomial_from_qp(len(omega),terms,coordinate_id=name)))
    labels=standalone.vertices(potential,metric,scalar,len(omega))
    row=dict(coordinates=name, field_sha256=hashlib.sha256(field.read_bytes()).hexdigest(),states=[])
    for state,target in [('ground',(0,0,0)),('bend',(1,0,0))]:
        start=perf_counter()
        cache=a.output/f'{name}_{state}_moments.npz'
        if cache.exists():
            with np.load(cache) as archive:
                terms={(int(p),tuple(map(int,w.split(','))) if w else ()):complex(v) for p,w,v in
                       zip(archive['orders'],archive['words'],archive['values'])}
        else:
            terms=centrifugal_coefficients_from_ladders(omega,target,vertices,taylor_order=6,
                  angular_order=8,backend='sparse',workers=1,checkpoint_root=a.output/'native-checkpoints')
            np.savez(cache, orders=np.array([p for p,w in terms]),
                     words=np.array([','.join(map(str,w)) for p,w in terms]),values=np.array(list(terms.values())))
        contract_seconds=perf_counter()-start
        # Keep independent Taylor and formal angular grades through native reduction.
        grouped={}
        for (p,word),value in terms.items():
            grouped.setdefault(p,{}).setdefault(len(word),{})[word]=value*CM1_TO_MHZ
        start=perf_counter()
        native=reduce_watson_a_series(grouped,taylor_order=6,maximum_order=8,tolerance=1e-12).evaluate()
        reduction_seconds=perf_counter()-start
        # Reuse compatible standalone checkpoints when available.
        moments=standalone.closed_moments(omega,labels,target,workers=1,checkpoint_root=a.output/'reference-checkpoints')
        reduced=standalone.apply_rotational_contact(standalone.order_angular_words(moments),7)
        reference=np.sum([standalone.extract(reduced,p) for p in range(7)],axis=0)
        # Native LOCK multiplies positive quartic basis operators by signed
        # coefficients; the conventional Watson D constants carry a minus.
        calculated=native.coefficients()[4:]/CM1_TO_MHZ
        calculated[:5] *= -1
        errors=np.asarray(calculated-reference)
        levels={}
        maximum=0.
        for J in (0,1,2,5,10):
            axes=angular_momentum_operators(J,'Ir')
            cylinder=(axes[0],axes[1]-1j*axes[2],axes[1]+1j*axes[2])
            matrix=np.zeros((2*J+1,)*2,complex)
            for (p,g),polynomial in reduced.items():
                for word,value in polynomial.items():
                    product=np.eye(2*J+1,dtype=complex)
                    for axis in word: product=product@cylinder[axis]
                    matrix+=value*CM1_TO_MHZ*product
            independent=np.linalg.eigvalsh((matrix+matrix.conj().T)/2)
            own=np.linalg.eigvalsh(native.hamiltonian(J))
            difference=float(np.max(abs(independent-own))*1e6)
            levels[str(J)]=difference; maximum=max(maximum,difference)
        state_row=dict(state=state,contraction_seconds=contract_seconds,reduction_seconds=reduction_seconds,
             native_cm=dict(zip(standalone.NAMES,map(float,calculated))),
             reference_cm=dict(zip(standalone.NAMES,map(float,reference))),
             maximum_error_cm=float(np.max(abs(errors))),
             max_error_by_degree_cm={str(d):float(np.max(abs(errors[start:stop]))) for d,start,stop in [(4,0,5),(6,5,12),(8,12,21)]},
             level_error_Hz=levels, maximum_level_error_Hz=maximum)
        row['states'].append(state_row)
        print(name,state,state_row['maximum_error_cm'],maximum,flush=True)
    row['shift_errors_cm']={key:(row['states'][1]['native_cm'][key]-row['states'][0]['native_cm'][key])-
                           (row['states'][1]['reference_cm'][key]-row['states'][0]['reference_cm'][key]) for key in standalone.NAMES}
    report['fields'].append(row)
    (a.output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
report['passed']=(max(s['maximum_level_error_Hz'] for r in report['fields'] for s in r['states']) < 1.
                  and max(s['maximum_error_cm'] for r in report['fields'] for s in r['states']) < 1e-14)
(a.output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
