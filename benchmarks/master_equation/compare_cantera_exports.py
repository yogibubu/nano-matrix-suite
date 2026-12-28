"""Independent Cantera evaluation of emitted CHEMKIN PLOG/Chebyshev data."""
from pathlib import Path
import hashlib,json,subprocess,sys
import numpy as np


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'packages/matrix-kinetics/src'))
    sys.path.insert(0,str(root/'reference/cantera'))
    import cantera as ct
    from matrix_kinetics.master_equation.rate_fitting import fit_plog,fit_chebyshev,AVOGADRO
    temperatures=np.linspace(200,1000,12);pressures=np.geomspace(1e3,1e7,6)
    law=lambda t,p:3e-12*(np.asarray(t)/300)**1.4*np.exp(-1.438776877*450/np.asarray(t))*(np.asarray(p)/1e5)**.4
    values=law(temperatures[:,None],pressures[None,:])
    fitted=fit_plog(temperatures,pressures,values,reaction_order=2)
    exported=fitted.chemkin('H + OH => H2O')
    entries=[]
    for line in exported.splitlines():
        if line.strip().startswith('PLOG /'):
            pressure,a,b,e=map(float,line.split('/')[1].split())
            entries.append((pressure*101325,ct.Arrhenius(a*1e-3,b,e*4184)))
    native=ct.PlogRate(entries)
    errors=[]
    for t in np.linspace(220,950,11):
        for p in np.geomspace(2e3,5e6,9):
            expected=float(fitted.evaluate(t,p))*AVOGADRO*1e-3
            errors.append(abs(native(t,p)/expected-1))
    plog_error=max(errors)
    # A declared exact low-degree log(T^-1,p) function avoids confusing
    # approximation error with exchange-format or unit conversion error.
    law=lambda t,p:10**(-10+200/np.asarray(t)+.2*np.log10(p)+10/np.asarray(t)*np.log10(p))
    values=law(temperatures[:,None],pressures[None,:])
    fitted=fit_chebyshev(temperatures,pressures,values,degrees=(1,1),reaction_order=2)
    exported_cheb=fitted.chemkin('H + OH => H2O')
    rows=[line.split('/')[1].split() for line in exported_cheb.splitlines() if line.strip().startswith('CHEB /')][1:]
    coefficients=np.array(rows,float);coefficients[0,0]-=3 # cm3/mol -> m3/kmol
    native=ct.ChebyshevRate(temperature_range=(200,1000),pressure_range=(1e3,1e7),data=coefficients)
    errors=[]
    for t in np.linspace(220,950,11):
        for p in np.geomspace(2e3,5e6,9):
            expected=float(fitted.evaluate(t,p))*AVOGADRO*1e-3
            errors.append(abs(native(t,p)/expected-1))
    cheb_error=max(errors)
    if max(plog_error,cheb_error)>1e-9:raise AssertionError((plog_error,cheb_error))
    report=dict(reference=dict(name='Cantera',version=ct.__version__,documentation='https://www.cantera.org/3.1/reference/kinetics/rate-constants.html'),
        pressure_temperature_points_per_representation=99,plog_relative_difference=plog_error,
        chebyshev_relative_difference=cheb_error,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'packages/matrix-kinetics/src/matrix_kinetics/master_equation').glob('*.py')},
        exported_plog=exported,exported_chebyshev=exported_cheb,
        scope='Exported numerical CHEMKIN records independently evaluated by Cantera after explicit pressure, activation-energy and concentration-unit conversion. This is not an import test of a complete thermochemical mechanism.')
    (root/'qualification/cantera_exports.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
