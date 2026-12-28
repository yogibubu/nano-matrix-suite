"""Exact origin jets for paired active/bath rotation; no electronic jobs."""
import hashlib,json,os
import numpy as np
from fit_three_hydrogen_surface import ROOT,BASE,save
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart
from matrix_smith.response_path import AdiabaticResponseChart
from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
from matrix_dvr.analytic_bath import AnalyticHarmonicBath
from matrix_trinity.adiabatic_coriolis import harmonic_mixed_rotation_counterterm


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it' and 'oracle' not in os.uname().nodename:
        raise RuntimeError('Remote numerical work only')
    out=BASE/'adiabatic_3D';modelpath=out/'bath_model.json';data=json.loads(modelpath.read_text())
    if not data['qualified']:raise ValueError('Unqualified bath model')
    bath=AnalyticHarmonicBath.from_dict(data['model']);cfg=np.load(ROOT/'DVR_NH2/chart.npz')
    definition=read_gic_definition_from_xyzin(ROOT/'DVR_NH2/smith.xyzin')
    chart=build_eckart_constrained_gic_chart(definition,cfg['reference_A'],cfg['masses_amu'],tolerance=2e-14,max_iterations=100)
    path=AdiabaticResponseChart(chart,definition,cfg['sonic_displacement_per_q'],data['active_modes'],data['bath_modes'],bath)
    raw=path.cartesian_jet(np.zeros(3),include_transverse=True,second=True)
    Ha=np.array(json.loads((BASE/'analytic_fit_lowenergy/selected_potential.json').read_text())['reference_hessian_cm'])
    Hb=bath.evaluate(np.zeros(3))['hessian'];scale=2*505379.0090099937/29979.2458
    reports={}
    for label in ('parent','13C','15N','D_syn','D_anti'):
        m=np.load(ROOT/'isotope_fields/transformed'/f'{label}.npz')['masses_amu']
        jet=mass_eckart_cartesian_jet(raw['coordinates_angstrom'],cfg['reference_A'],m,raw['tangents'],raw['second_derivatives'])
        x,D,DD=jet['coordinates_angstrom'],jet['tangents'],jet['second_derivatives']
        R=np.cross(np.eye(3)[:,None,:],x[None,:,:]).transpose(1,2,0)
        V=np.concatenate([D,R],axis=2);mass=np.einsum('iap,i,iaq->pq',V,m,V);inverse=np.linalg.inv(mass);G=scale*inverse
        if np.max(abs(G[:12,12:]))>1e-8:raise ValueError('Non-Eckart origin')
        I=mass[12:,12:]
        Ga=scale*np.linalg.inv(mass[:3,:3]-mass[:3,12:]@np.linalg.solve(I,mass[12:,:3]))
        Gb=scale*np.linalg.inv(mass[3:12,3:12]-mass[3:12,12:]@np.linalg.solve(I,mass[12:,3:12]))
        derivatives=[]
        for k in range(12):
            dR=np.cross(np.eye(3)[:,None,:],D[:,:,k][None,:,:]).transpose(1,2,0)
            dV=np.concatenate([DD[:,:,:,k],dR],axis=2)
            dmass=np.einsum('iap,i,iaq->pq',dV,m,V);dmass+=dmass.T
            derivatives.append(-scale*inverse@dmass@inverse)
        derivatives=np.array(derivatives)
        a=derivatives[3:12,:3,12:].transpose(1,0,2);dc=derivatives[:3,3:12,12:]
        harmonic=harmonic_mixed_rotation_counterterm(Ga,Ha,Gb,Hb,a,dc)
        np.savez_compressed(out/f'mixed_origin_{label}.npz',Ga=Ga,Gb=Gb,Ha=Ha,Hb=Hb,a=a,dc=dc,
            harmonic_paired_tensor_cm=harmonic['paired_tensor_cm'],masses_amu=m,
            bath_model_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest())
        reports[label]=dict(harmonic_paired_tensor_MHz=(harmonic['paired_tensor_cm']*29979.2458).tolist(),
            active_frequencies_cm=harmonic['active_frequencies_cm'].tolist(),bath_frequencies_cm=harmonic['bath_frequencies_cm'].tolist(),
            maximum_origin_mixed_rotation_cm=float(np.max(abs(G[:12,12:]))),
            derivatives='Exact native chart curvature, analytic response second jet and isotope Eckart second jet',
            model='Fixed origin quadratic bath and linear mixed rotation vertex; paired DVR minus matching harmonic counterterm',new_QM_jobs=0)
    save(out/'mixed_origin_report.json',reports)


if __name__=='__main__':main()
