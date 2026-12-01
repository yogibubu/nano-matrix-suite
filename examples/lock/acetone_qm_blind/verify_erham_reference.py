"""Replay and independently refit the official acetone ERHAM demonstration.

The reference input is data; all Hamiltonian matrices and derivatives come
from LOCK's general effective two-motion backend. No external executable is
used. The complete source dataset, including blends, is retained.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from matrix_rovib.erham import ERHAMFourierTerm, ERHAMKPRTerm, ERHAMModel, ERHAMPeriodicMotion
from matrix_rovib.erham_fit import (
    ERHAMMotionVariable, ERHAMObservation, collapse_erham_blends,
    erham_model_coefficients, evaluate_erham_observations, fit_erham_mixed,
    replace_erham_coefficients,
)

ROOT = Path(__file__).resolve().parents[3]
EXPECTED = {
    'ac10x-r3.in': '1eee93e6aca0ddba2bfb6ebda46372ce53650c06346481af1a8cec3f8862a4d5',
    'ac10x-r3.out': '7251f3cb93a1cc795821945f1e1e6174c63f14a755810fb732496cf69f47fc16',
}
WATSON = ('A','B','C','DeltaJ','DeltaJK','DeltaK','deltaJ','deltaK',
           'PhiJ','PhiJK','PhiKJ','PhiK','phiJ','phiJK','phiK')


def number(value):
    return float(value.replace('D','E').replace('d','e'))


def level(J, label):
    return (J, label//2, (2*J+2-label)//2)


def load_reference(directory):
    for filename, digest in EXPECTED.items():
        if hashlib.sha256((directory/filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f'primary source digest mismatch: {filename}')
    source = (directory/'ac10x-r3.in').read_text().splitlines()
    constants = [number(v) for row in source[4:8] for v in row.split()]
    header = source[1].split(); axis = source[2].split()
    if int(header[2]) != 1 or int(axis[0]) != 3:
        raise ValueError('this reference requires one vibrational state and equivalent threefold motions')
    terms, fourier, fitted = [], [], list(WATSON)
    for row in source[9:]:
        t=row.split(); q1,q2,meg,k,p,r=map(int,t[:6])
        if not meg: break
        name=f'q{q1}_{q2}_{meg}_{k}_{p}_{r}'; value=number(t[6])
        if k==p==r==0 and meg==1:
            fourier.append(ERHAMFourierTerm(name,value,((q1,q2),),operator_frame='effective-phase'))
        else:
            terms.append(ERHAMKPRTerm(name,value,(q1,q2),abs(k),p,r,trig_parity=meg,imaginary=k<0))
        if int(t[7]): fitted.append(name)
    model = ERHAMModel(
        motions=(ERHAMPeriodicMotion(float(axis[1]),math.radians(float(axis[3]))),)*2,
        species={'00':(0,0),'01':(0,1),'11':(1,1),'12':(1,-1)},
        rotational_MHz=tuple(constants[:3]), quartic_MHz=tuple(v*1e-3 for v in constants[3:8]),
        sextic_MHz=tuple(v*1e-6 for v in constants[8:15]),
        fourier_terms=tuple(fourier),kpr_terms=tuple(terms),equivalent_motions=True,
        symmetry_code=int(header[0]),projection_sign=int(header[1]),
    )
    rows=[]; active_blend=None; source_indices=[]; blend=[]
    start=next(i for i,r in enumerate(source) if r.split()[:2]==['-1','0'])+1
    for line_number, row in enumerate(source[start:],start+1):
        t=row.split()
        try:
            q1,q2,ju,nu,jl,nl=map(int,t[:6]);freq,ble,sigma=map(float,t[6:9])
        except (ValueError,IndexError): continue
        if q1<0: break
        if ble==0:
            if active_blend is not None: raise ValueError('unterminated blend')
            feature=f'line-{line_number}'
        else:
            if active_blend is None: active_blend=f'blend-{line_number}'
            feature=active_blend
        # ERHAM copies frequency and uncertainty from the first component.
        if ble and rows and rows[-1].feature_id==feature:
            freq=rows[-1].frequency_MHz; sigma=rows[-1].uncertainty_MHz if rows[-1].role=='training' else 0.
        rows.append(ERHAMObservation(f'{q1}{q2}',level(ju,nu),level(jl,nl),freq,
            sigma if sigma>0 else 1.,feature_id=feature,role='training' if sigma>0 else 'excluded',
            blend_weight=abs(ble) if ble else 1.))
        source_indices.append(line_number);blend.append(ble)
        if ble<0: active_blend=None
    output=(directory/'ac10x-r3.out').read_text().splitlines()
    start=max(i for i,r in enumerate(output) if 'OLD PARAMETER' in r)
    values={}
    for row in output[start+1:]:
        if 'CORRELATION MATRIX' in row: break
        try:
            if 'RHO1' in row: index=1
            elif 'BETA1' in row: index=2
            elif len(row[:9].split())==2: index=int(row[:9].split()[1])
            else: continue
            values[index]=number(row[20:40].strip())
        except (ValueError,IndexError): continue
    if set(values)!=set(range(1,41)):raise ValueError('incomplete reference parameters')
    updates={name:values[k+3]*(1 if k<3 else 1e-3 if k<8 else 1e-6) for k,name in enumerate(WATSON)}
    updates.update({name:values[k+3] for k,name in enumerate(fitted) if k>=15})
    final=replace_erham_coefficients(model,updates)
    final=replace(final,motions=(ERHAMPeriodicMotion(values[1],math.radians(values[2])),)*2)
    # Match transition ordinal, not the physical file line (blank lines occur).
    printed={}
    cycle=max(i for i,r in enumerate(output[:start]) if '*  CYCLE' in r)
    for row in output[cycle:start]:
        t=row.split()
        if len(t) in (13,14) and t[0].isdigit() and t[1] in model.species:
            printed[int(t[0])-1]=dict(observed=float(t[8]),residual=-float(t[11]))
    if len(printed)!=len(rows):raise ValueError('incomplete reference transition table')
    return model, final, tuple(rows), fitted, source_indices, np.array(blend), printed


def load_fixture(path):
    """Read the source-derived fixture without network or a Fortran runtime."""
    payload=json.loads(path.read_text())
    if payload['source_digests'] != EXPECTED:
        raise ValueError('unexpected primary data provenance')
    def model(raw):
        fields=dict(raw)
        fields['motions']=tuple(ERHAMPeriodicMotion(**r) for r in raw['motions'])
        fields['species']={k:tuple(v) for k,v in raw['species'].items()}
        fields['fourier_terms']=tuple(ERHAMFourierTerm(**dict(r,harmonics=tuple(map(tuple,r['harmonics'])))) for r in raw['fourier_terms'])
        fields['kpr_terms']=tuple(ERHAMKPRTerm(**dict(r,harmonic=tuple(r['harmonic']))) for r in raw['kpr_terms'])
        for key in ('rotational_MHz','quartic_MHz','sextic_MHz','octic_MHz'):
            fields[key]=tuple(raw[key])
        return ERHAMModel(**fields)
    rows=[];lines=[];blend=[];printed={}
    for k,raw in enumerate(payload['observations']):
        fields={key:value for key,value in raw.items()
                if key not in ('source_line','blend_coefficient','reference_calculated_MHz')}
        fields['upper']=tuple(fields['upper']);fields['lower']=tuple(fields['lower'])
        rows.append(ERHAMObservation(**fields));lines.append(raw['source_line']);blend.append(raw['blend_coefficient'])
        printed[k]=dict(observed=raw['frequency_MHz'],residual=raw['reference_calculated_MHz']-raw['frequency_MHz'])
    return (model(payload['initial_model']),model(payload['reference_model']),tuple(rows),
            payload['active_linear_parameters'],lines,np.array(blend),printed)


def summarize(model, observations):
    calc,_=evaluate_erham_observations(model,observations)
    y,sigma,pred,_,ids=collapse_erham_blends(observations,calc,np.empty((len(calc),0)))
    residual=pred-y
    return dict(component_count=len(calc),feature_count=len(ids),rms_MHz=float(np.sqrt(np.mean(residual**2))),
        chi_square=float(np.sum((residual/sigma)**2)),weighted_rms=float(np.sqrt(np.mean((residual/sigma)**2)))),calc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,help='optional original primary files; otherwise use the source-derived offline fixture')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--fit',action='store_true')
    a=p.parse_args(); started=time.perf_counter()
    with threadpool_limits(limits=1):
        initial,reference,rows,names,lines,blend,printed=(load_reference(a.source) if a.source is not None
            else load_fixture(Path(__file__).with_name('erham_reference.json')))
        calc,_=evaluate_erham_observations(reference,rows)
        eligible=np.array([b==0 for b in blend])
        reference_freq=np.array([v.frequency_MHz+printed[i]['residual'] for i,v in enumerate(rows)])
        differences=calc-reference_freq
        selected=tuple(r for r in rows if r.role=='training')
        metrics,_=summarize(reference,selected)
        report=dict(schema='matrix.lock.acetone_erham_reference.v1',
            source_digests=EXPECTED,source_url='http://info.ifpan.edu.pl/~kisiel/introt/erham/',
            replay=dict(unblended_count=int(eligible.sum()),maximum_difference_MHz=float(np.max(abs(differences[eligible]))),
                printed_precision_MHz=.0001,metrics=metrics),
            source_lines=lines,calculated_MHz=calc.tolist(),
            reference_difference_MHz=differences.tolist(),
            scope='complete official demonstration; native general effective Hamiltonian, independently of QC primitive-surface adequacy')
        if report['replay']['maximum_difference_MHz']>7e-5:
            raise AssertionError(f"native reference mismatch: {report['replay']}")
        a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2)+'\n')
        print(report['replay'],flush=True)
        if a.fit:
            motion=(ERHAMMotionVariable('rho',(1.,1.),(0.,0.),1e-4),
                    ERHAMMotionVariable('beta',(0.,0.),(1.,1.),1e-3))
            result=fit_erham_mixed(initial,selected,names,motion,maximum_iterations=6,damping=1.,collapse_blends=True)
            fitted,_=summarize(result.model,selected)
            fitted['standard_deviation_40_parameters']=math.sqrt(fitted['chi_square']/(fitted['feature_count']-40))
            report['fit']=dict(metrics=fitted,history=[asdict(r) for r in result.history],
                parameters=erham_model_coefficients(result.model),motions=[asdict(r) for r in result.model.motions],
                parameter_names=result.parameter_names)
            print(report['fit']['metrics'],flush=True)
        report['seconds']=time.perf_counter()-started
        a.out.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
