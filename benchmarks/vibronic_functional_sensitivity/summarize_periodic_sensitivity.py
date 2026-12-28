"""Separate torsional-shape and electronic-gap sensitivity from completed profiles."""
import argparse,json,hashlib,socket
from pathlib import Path
import numpy as np
from scipy.integrate import trapezoid


def profile_control(previous,current):
    x=current[:,0];y=current[:,1];old=np.interp(x,previous[:,0],previous[:,1])
    old=old/trapezoid(old,x);y=y/trapezoid(y,x)
    return dict(normalized_L1=float(trapezoid(abs(old-y),x)),maximum_difference_relative_peak=float(max(abs(old-y))/max(y)),centroid_change_cm=float(trapezoid(x*(y-old),x)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('experiment',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--absorption-shift-cm',type=float,required=True);p.add_argument('--expected-host',required=True);a=p.parse_args()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    a.output.mkdir(exist_ok=True,parents=True)
    raw=json.loads(a.experiment.read_text());x=np.array(raw['wavelength_nm'],float);ex=np.array(raw['value'],float);keep=(x>=300)&(x<=410);x=x[keep];ex=ex[keep]/max(ex[keep])
    delta=json.loads((a.root/'torsion-functional-delta-20261102/result.json').read_text())
    gap=(delta['cases']['S1']['frozen']['absolute_reference_delta_hartree']-delta['cases']['S0']['frozen']['absolute_reference_delta_hartree'])*219474.6313705
    profiles={};report=dict(host=socket.getfqdn(),new_electronic_jobs=0,temperature_K=298.15,sigma_cm=100.,
        electronic_gap_delta_cm=gap,shared_absorption_calibration_cm=a.absorption_shift_cm,emission_fit=False,
        model='Two explicit torsional DVR coordinates, fixed original harmonic bath and FC/HT operator. No adiabatic/displaced bath response in either member of this matched sensitivity pair.',
        basis_controls={},observables={},sources={})
    for name,folder in [('CAM','direct-CAM-spectral-sensitivity-20261102'),('PBE0','direct-PBE0-spectral-reference-20261102')]:
        data={}
        for count in (31,41,51):
            path=a.root/(folder if count<51 else f'direct-{name}-spectral-basis51-20261102')/f'emission-basis{count}.tsv'
            data[count]=np.loadtxt(path);report['sources'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        report['basis_controls'][name]={f'{old}_to_{new}':profile_control(data[old],data[new]) for old,new in ((31,41),(41,51))}
        for label,delta_gap in ([(name,0.)] if name=='PBE0' else [('CAM_shape',0.),('CAM_shape_and_gap',gap)]):
            d=data[51];y=np.interp(1e7/x-a.absorption_shift_cm-delta_gap,d[:,0],d[:,1],left=0,right=0)*(1e7/x)**5/1e7;y/=max(y);profiles[label]=y
            shoulder=(x>=318)&(x<=328);main=(x>=332)&(x<=345)
            report['observables'][label]=dict(maximum_nm=float(x[np.argmax(y)]),peak_normalized_RMS=float(np.sqrt(np.mean((y-ex)**2))),shoulder_main_area_ratio=float(trapezoid(y[shoulder],x[shoulder])/trapezoid(y[main],x[main])))
        low=[]
        for state in (0,1):
            z=np.load(a.root/f'direct-{name}-spectral-basis51-20261102'/f'S{state}-basis51.npz');low.append(z['energies_cm'][:24])
        np.savez(a.output/(name+'-low-levels.npz'),S0=low[0],S1=low[1])
    columns=[x,ex]+[profiles[k] for k in ('PBE0','CAM_shape','CAM_shape_and_gap')]
    np.savetxt(a.output/'functional-emission.tsv',np.array(columns).T,header='wavelength_nm experiment PBE0 CAM_shape CAM_shape_and_gap')
    r=json.loads((a.root/'direct-CAM-refinement-audit-20261102/result.json').read_text())
    report['direct_fit']=dict(selection=r['selection'],control_scope=r['control_scope'],**{k:r['cases']['S1'][k] for k in ('frozen','controls','qualified_controls')})
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
