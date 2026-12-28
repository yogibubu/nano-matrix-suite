"""Finite, analytic nuclear continuum qualification, intended for a remote host."""
from pathlib import Path
import json, argparse, socket, time
import numpy as np
from scipy.integrate import trapezoid
from matrix_sparks.nuclear_continuum import (
    nuclear_radial_model, nuclear_source_correlation,
    nuclear_density_from_correlation, photodissociation_cross_section)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    start=time.perf_counter()
    center,width=3.,.65
    normalization=np.sqrt(np.sqrt(np.pi)*width*(1-np.exp(-center**2/width**2)))
    def source(r):
        return ((np.exp(-.5*((r-center)/width)**2)-np.exp(-.5*((r+center)/width)**2))/normalization)[:,None]
    def analytic(k,mass):
        integral=np.sqrt(2*np.pi)*width*np.exp(-.5*(width*k)**2)*np.sin(k*center)/normalization
        return 2*mass/(np.pi*k)*integral**2
    momenta=np.linspace(.35,4.8,121)
    report={'schema':'matrix.nuclear-continuum.qualification.v1','host':socket.gethostname(),
            'source':'normalized odd Gaussian pair on radial half-line','cases':[]}
    for order,step in [(8,1.0),(10,.75)]:
        for mass in [1.,1836.15267343]:
            model=nuclear_radial_model(np.linspace(0,24,round(24/step)+1),lambda r:0*r,source,
                reduced_mass=mass,asymptote=0.,order=order)
            energies=momenta**2/(2*mass)
            spectra={};unitarity={}
            for method in ['spectral','sparse']:
                solver=model.outgoing(method=method)
                results=[solver.evaluate(e) for e in energies]
                spectra[method]=np.array([abs(x.amplitudes[0,0])**2 for x in results])
                unitarity[method]=max(float(abs(abs(x.scattering[0,0])**2-1)) for x in results)
            exact=analytic(momenta,mass)
            err=max(abs(spectra['spectral']-exact))/max(exact)
            agree=max(abs(spectra['spectral']-spectra['sparse']))/max(exact)
            assert err<2e-6,(order,mass,err)
            assert agree<1e-7,(order,mass,agree)
            assert max(unitarity.values())<1e-9
            assert abs(model.source_norms[0]-1)<1e-8
            case={'order':order,'elements':len(model.operators.basis.breakpoints)-1,'mass':mass,
                  'analytic_peak_normalized_error':float(err),'solver_peak_normalized_difference':float(agree),
                  'unitarity_error':unitarity,'source_norm':float(model.source_norms[0])}
            report['cases'].append(case)
    # TD at unit mass; for fixed mass-scaled potential/source t scales by mass.
    model=nuclear_radial_model(np.linspace(0,100,101),lambda r:0*r,source,
        reduced_mass=1.,asymptote=0.,order=8)
    times=np.linspace(0,640,6401)
    td=nuclear_source_correlation(model,times,absorber_start=15.,absorber_strength=2.)
    energies=momenta**2/2
    density=nuclear_density_from_correlation(times,td['correlation'],energies)[:,0]
    exact=analytic(momenta,1.)
    error=max(abs(density-exact))/max(exact)
    report['td']={'peak_normalized_error':float(error),'final_norm':float(td['final_norms'][0]),
        'minimum_density':float(min(density)),'duration_au':float(times[-1]),'time_step_au':float(times[1]),
        'absorber_start_bohr':15.,'absorber_strength_hartree':2.,
        'unitarity_replaced_by_monotone_norm':bool(np.max(np.diff(td['propagated_norms'][:,0]))<1e-9)}
    assert error<.01,error
    assert np.max(np.diff(td['propagated_norms'][:,0]))<1e-9
    # Direct analytic completeness over a broad momentum interval.
    k=np.linspace(.0001,15,30001)
    integral=trapezoid(analytic(k,1.)*k,x=k)
    assert abs(integral-1)<1e-8
    report['analytic_continuum_strength_integral']=float(integral)
    report['cross_section_prefactor_check_a0sq']=float(photodissociation_cross_section(
        [.4],[[1.]],polarization_factor=1/3)[0,0])
    report['elapsed_seconds']=time.perf_counter()-start
    report['status']='passed'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    np.savez(args.output.with_suffix('.npz'),momenta=momenta,energies_hartree=energies,
        analytic_density=exact,td_density=density,times_au=times,correlation=td['correlation'])
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
