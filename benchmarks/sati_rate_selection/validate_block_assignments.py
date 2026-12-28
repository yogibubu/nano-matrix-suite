"""Check full-mode assignments against converged unbinned Gaussian block tables."""
import argparse,hashlib,json,socket
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--request',type=Path,required=True)
    p.add_argument('--reports',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();request=json.loads(a.request.read_text())
    if socket.getfqdn().casefold()!=request['compute_host'].casefold():raise RuntimeError('Remote compute host required')
    import numpy as np
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
    from matrix_trinity.vibronic_gaussian_blocks import zero_temperature_gaussian_blocks,gaussian_block_line_strengths
    from matrix_trinity.vibronic_workflow import vibronic_json_value
    root=Path(request['output']);converged=json.loads((root/'converged.json').read_text());budget=converged['budget']
    identity=json.loads((root/'input-identity.json').read_text())
    if (identity['model_sha256']!=hashlib.sha256(Path(request['model']).read_bytes()).hexdigest()
            or any(identity[k]!=request[k] for k in ('kind','matrix_tolerance','operator_relative_tolerance','channel_weights','maximum_quanta'))):
        raise ValueError('Assignment tables and requested source model differ')
    x=np.load(request['model']);m=HarmonicVibronicModel(x['wi'],x['wf'],x['J'],x['shift'],float(x['gap']),x['mu'],x['gradient'])
    prepared=zero_temperature_gaussian_blocks(m,kind=request['kind'],matrix_tolerance=request['matrix_tolerance'],
        operator_relative_tolerance=request['operator_relative_tolerance'],channel_weights=request['channel_weights'])
    def table(label):
        d=np.load(root/f'{label}-{budget}.npz');return d['states'],d['strength']
    fc=[table('FC'+str(i)) for i in range(len(prepared['fc_models']))];ops=[table('operator'+str(i)) for i in range(3)]
    reports=[json.loads(path.read_text()) for path in a.reports]
    last=reports[-1];windows=[]
    for i,window in enumerate(last['windows']):
        rows=window['assignments'];q=np.array([v['final_quanta'] for v in rows])
        exact=np.array([v['line_strengths'][0] for v in rows]);reconstructed=gaussian_block_line_strengths(prepared,fc,ops,q)
        relative=np.abs(reconstructed['strengths']-exact)/np.maximum(exact,np.finfo(float).tiny)
        if relative.max(initial=0)>request.get('assignment_strength_tolerance',1e-6):
            raise ArithmeticError('Unbinned block strengths do not reproduce the full-state assignments')
        old=[{tuple(row['final_quanta']):row for row in report['windows'][i]['assignments']} for report in reports[:-1]]
        common=[len(set(v)&{tuple(row['final_quanta']) for row in rows}) for v in old]
        for j,row in enumerate(rows):
            row['block_reconstructed_strength']=float(reconstructed['strengths'][j]);row['block_relative_error']=float(relative[j])
            row['excited_mode_frequencies_cm']=[dict(mode=k+1,frequency_cm=float(m.final_frequencies_cm[k]),quanta=int(v)) for k,v in enumerate(row['final_quanta']) if v]
        windows.append(dict(window_cm=window['window_cm'],assignment_count=len(rows),
            common_with_previous_reports=common,maximum_unbinned_relative_strength_error=float(relative.max(initial=0)),assignments=rows))
    a.output.write_text(json.dumps(vibronic_json_value(dict(host=socket.getfqdn(),windows=windows,
        source_reports=[str(v) for v in a.reports],source_block_budget=budget,
        line_strengths_reweighted=False,full_state_labels_preserved=True)),indent=2)+'\n')
    print([(v['assignment_count'],v['common_with_previous_reports'],v['maximum_unbinned_relative_strength_error']) for v in windows])


if __name__=='__main__':main()
