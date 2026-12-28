"""Sensitivity of FC/HT experimental discrepancies, without statistical claims.

The finite grid below varies analysis conventions; its range is not an
experimental confidence interval. Electronic and nuclear inputs stay fixed.
"""
from pathlib import Path
import argparse,json,socket
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    baseline=json.loads((a.root/'comparison.json').read_text());rows=[]
    for kind in ('absorption','emission'):
        case='anthracene-'+kind
        exp=json.loads((a.root/(case+'-experiment.json')).read_text())
        x=np.asarray(exp['wavelength_nm'],float);y=np.asarray(exp['value'],float)
        lo,hi=baseline['cases'][case]['window_nm'];shift=baseline['cases'][case]['shared_absorption_alignment_cm']
        profiles={name:np.loadtxt(a.root/folder/case/'fine-spectrum.tsv',skiprows=1)
                  for name,folder in [('FC','calculations'),('FCHT','fcht-calculations')]}
        for trim in (0.,5.,10.):
            keep=(x>=lo+trim)&(x<=hi-trim);xx=x[keep];yy=y[keep]
            for delta in (-100.,0.,100.):
                signals={name:np.interp(1e7/xx-shift-delta,d[:,0],d[:,1],left=0.,right=0.)
                         *(1e7/xx)**(1 if kind=='absorption' else 5) for name,d in profiles.items()}
                for normalization in ('peak','area'):
                    def normalize(signal):
                        return signal/(max(signal) if normalization=='peak' else np.trapezoid(signal,xx))
                    target=normalize(yy)
                    errors={name:float(np.sqrt(np.mean((normalize(signal)-target)**2))) for name,signal in signals.items()}
                    rows.append(dict(kind=kind,trim_nm=trim,extra_shift_cm=delta,normalization=normalization,
                                     errors=errors,FCHT_improves=errors['FCHT']<errors['FC']))
    summary={kind:{'improved_cases':sum(r['FCHT_improves'] for r in rows if r['kind']==kind),
                   'cases':sum(r['kind']==kind for r in rows),
                   'peak_RMS_gain_range':[float(fn([r['errors']['FC']-r['errors']['FCHT'] for r in rows if r['kind']==kind and r['normalization']=='peak'])) for fn in (min,max)]}
             for kind in ('absorption','emission')}
    a.output.write_text(json.dumps(dict(host=socket.getfqdn(),interpretation='Analysis-convention sensitivity, not a statistical uncertainty estimate',summary=summary,rows=rows),indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
