"""Independent oscillator quadrature for translated finite-temperature FC/HT."""
from pathlib import Path
import argparse,json,socket
import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,PHASE_PER_CM_FS
from matrix_trinity.vibronic_td import harmonic_vibronic_correlation
from matrix_trinity.displaced_gaussian_bath import DisplacedGaussianBath


def oscillator_waves(x,count):
    value=np.empty((len(x),count));value[:,0]=np.pi**(-.25)*np.exp(-x*x/2)
    value[:,1]=np.sqrt(2)*x*value[:,0]
    for n in range(1,count-1):value[:,n+1]=(np.sqrt(2)*x*value[:,n]-np.sqrt(n)*value[:,n-1])/np.sqrt(n+1)
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    model=HarmonicVibronicModel(np.array([210.]),np.array([310.]),np.ones((1,1)),np.array([.4]),0.,np.array([1.,0.,0.]),np.zeros((3,1)))
    initial=np.array([[-.3],[0.],[.5]]);final=np.array([[.2],[-.1],[-.4]])
    constants=np.array([[.8,.2,-.1],[1.,-.2,.3],[.5,.4,.2]]);gradient=np.array([[.2],[-.1],[.04]])
    times=np.array([0.,.25,10.,50.,123.]);base=harmonic_vibronic_correlation(model,times,temperature_K=298.15,kind='absorption',operator='FC',include_origin=False)['correlation']
    kernel=DisplacedGaussianBath(model,initial,final,constants,gradient,298.15,direction=1)
    nodes,weights=np.polynomial.legendre.leggauss(220);x=nodes*14;weights*=14
    phi=oscillator_waves(x,60);A=np.sqrt(310/210);amplitudes=[]
    for di,df,c in zip(initial[:,0],final[:,0],constants):
        k=.4+A*di-df;other=oscillator_waves(A*x+k,100)
        op=c[None,:]+(x+di)[:,None]*gradient[:,0]
        amplitudes.append(np.sqrt(A)*np.einsum('xf,xc,xi,x->cfi',other,op,phi,weights,optimize=True))
    v=np.array(amplitudes);pop=np.exp(-np.arange(60)*210/(.6950348004861274*298.15));pop/=pop.sum()
    energy=np.arange(100)[:,None]*310-np.arange(60)[None,:]*210
    rows=[]
    for it,t in enumerate(times):
        direct=np.einsum('acfi,bcfi,fi,i->ab',v,v,np.exp(-1j*PHASE_PER_CM_FS*t*energy),pop,optimize=True)
        analytic=kernel.evaluate(t,base[it]);error=float(abs(direct-analytic).max());rows.append(dict(time_fs=float(t),maximum_error=error))
    report=dict(host=socket.getfqdn(),independent_reference='220-point coordinate quadrature, 60 initial/100 final oscillator states',cases=rows,passed=max(r['maximum_error'] for r in rows)<1e-9)
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    if not report['passed']:raise RuntimeError('Translated Gaussian kernel failed independent quadrature')

if __name__=='__main__':main()
