"""User-requested H2O/H2O+ test from raw GDV B3LYP/6-31+G* output.

This validation uses GDV's rectilinear modal QFF and a Condon nuclear overlap,
not a bound-bound electric transition dipole or an absolute photoionization
cross section. Production SAM contractions and wavefunctions are general.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
REPOSITORY=ROOT.parents[1]
sys.path[:0]=[str(p) for p in (REPOSITORY/'packages').glob('*/src')]
import hashlib
from itertools import permutations, product
import json
import re
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import eval_hermite, factorial
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_gaussian.anharmonic_cubic import read_gaussian_anharmonic_normal_cubic
from matrix_gaussian.normal_qff import _ROW3,_ROW4
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import SAMVPT2Field, sam_vpt2_wavefunction, vpt2_vibronic_ti, HarmonicVibronicModel
from matrix_trinity.vibronic_workflow import vibronic_json_value


def read(name):
    log=ROOT/'results'/(name+'.log'); fchk=log.with_suffix('.fchk')
    data=read_gaussian_fchk(fchk); mapping=read_gaussian_anharmonic_normal_cubic(log)
    n=len(data.harmonic_frequencies_cm); arrays=[np.zeros((n,)*degree) for degree in (3,4)]
    lines=log.read_text().splitlines(); counts={}
    for tensor,heading,regex,degree in zip(arrays,
            ('CUBIC FORCE CONSTANTS IN NORMAL MODES','QUARTIC FORCE CONSTANTS IN NORMAL MODES'),
            (_ROW3,_ROW4),(3,4),strict=True):
        start=max(i for i,line in enumerate(lines) if heading in line)
        end=next(i for i in range(start+1,len(lines)) if f'Num. of {degree}' in lines[i])
        count=0
        for line in lines[start:end]:
            row=regex.match(line)
            if row is None:continue
            indices=tuple(mapping.anharmonic_to_harmonic[int(row.group(k))-1]-1 for k in range(1,degree+1))
            for key in set(permutations(indices)):tensor[key]=float(row.group(degree+1))
            count+=1
        counts[str(degree)]=count
    # Coverage is verified against the GDV symmetry analysis, not inferred
    # by reversing the frequency order or fitting missing coefficients.
    text='\n'.join(lines)
    expected_c=int(re.findall(r'Third derivatives\s*:\s*\d+\s+(\d+)',text)[-1])
    expected_q=int(re.findall(r'Fourth derivatives:\s*total\s*\d+\s+(\d+)',text)[-1])
    if (counts['3'],counts['4'])!=(expected_c,expected_q):
        raise ValueError('printed QFF does not contain every symmetry-allowed derivative')
    if n>3:raise ValueError('this benchmark requires a complete three-mode QFF; no four-distinct-index inference')
    field=SAMVPT2Field(data.harmonic_frequencies_cm,*arrays)
    modes=gaussian_cartesian_modes_to_mass_weighted(data.normal_modes,data.masses_amu)
    source=dict(log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
        fchk_sha256=hashlib.sha256(fchk.read_bytes()).hexdigest(),
        anharmonic_to_harmonic=list(mapping.anharmonic_to_harmonic),printed_derivative_counts=counts,
        symmetry_allowed_derivative_counts=dict(cubic=expected_c,quartic=expected_q),
        derivative_precision='reduced FI coefficients printed to 5 decimals in cm^-1; symmetry-forbidden coefficients zero',
        elapsed_seconds=float(re.findall(r'Elapsed time:\s+\d+ days\s+\d+ hours\s+\d+ minutes\s+([\d.]+) seconds',text)[-1]))
    return data,field,modes,source


def make_model(initial,final,ui,uf):
    if not np.array_equal(initial.masses_amu,final.masses_amu):raise ValueError('isotope masses differ')
    mass=initial.masses_amu; xi=initial.cartesian_coordinates_bohr;xf=final.cartesian_coordinates_bohr
    xi=xi-np.average(xi,axis=0,weights=mass);xf=xf-np.average(xf,axis=0,weights=mass)
    a,_,b=np.linalg.svd((xf*mass[:,None]).T@xi)
    rotation=a@np.diag([1.,1.,np.linalg.det(a@b)])@b
    xf=xf@rotation;uf=np.einsum('tac,cd->tad',uf.reshape(-1,len(mass),3),rotation).reshape(3,-1)
    j=uf@ui.T
    k=np.sqrt(CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM*(uf@(np.sqrt(mass)[:,None]*(xi-xf)).ravel())
    model=HarmonicVibronicModel(initial.harmonic_frequencies_cm,final.harmonic_frequencies_cm,
        j,np.sqrt(final.harmonic_frequencies_cm)*k,
        (final.total_energy_hartree-initial.total_energy_hartree)*CM_PER_HARTREE,
        [1.,0.,0.],np.zeros((3,3)),provenance=dict(
            coordinate_model='mass-weighted Eckart-aligned GDV rectilinear normal modes',
            spectroscopy='Condon nuclear overlaps for ionization; no photoelectron continuum matrix element'))
    return model


def quadrature(model,initial,final,states,points=12):
    wi=model.initial_frequencies_cm;wf=model.final_frequencies_cm;j=model.mode_map
    k=model.final_shift_dimensionless/np.sqrt(wf)
    precision=np.diag(wi)+(j.T*wf)@j;center=np.linalg.solve(precision,-j.T@(wf*k))
    nodes,weights=hermgauss(points);indices=np.array(list(product(range(points),repeat=3)))
    z=nodes[indices];weight=np.prod(weights[indices],axis=1)/np.pi**1.5
    x=center+np.sqrt(2)*np.linalg.solve(np.linalg.cholesky(precision).T,z.T).T
    qi=x*np.sqrt(wi);qf=(x@j.T+k)*np.sqrt(wf)
    def waves(field,state,q):
        wave=sam_vpt2_wavefunction(field,state);values=np.zeros((3,len(q)),complex)
        for order,coefficients in enumerate(wave.orders):
            for occupation,coefficient in coefficients.items():
                polynomial=np.ones(len(q))
                for mode,n in enumerate(occupation):polynomial*=eval_hermite(n,q[:,mode])/np.sqrt(2.**n*factorial(n))
                values[order]+=coefficient*polynomial
        return values
    source=waves(initial,(0,0,0),qi)
    # Independent physical normalization/Jacobian; do not reuse SATI's Gaussian generator.
    center_qi=center*np.sqrt(wi);center_qf=(j@center+k)*np.sqrt(wf)
    ground=(2.**1.5*np.prod(wi*wf)**.25*np.sqrt(abs(np.linalg.det(j)))
        /np.sqrt(np.linalg.det(precision))*np.exp(-.5*(center_qi@center_qi+center_qf@center_qf)))
    result=[]
    for state in states:
        target=waves(final,state,qf)
        result.append([ground*sum(np.dot(weight,source[k]*target[order-k].conj()) for k in range(order+1)) for order in range(3)])
    return np.array(result)


def main():
    di,fi,ui,pi=read('h2o');df,ff,uf,pf=read('h2o_plus')
    model=make_model(di,df,ui,uf)
    # Ground band, fundamentals and bending overtone: explicitly bounded test.
    states=[(0,0,0),(1,0,0),(0,1,0),(0,0,1),(2,0,0)]
    result=vpt2_vibronic_ti(model,fi,ff,final_states=states,operator='FC',workers=2)
    independent=quadrature(model,fi,ff,states)
    error=float(np.max(abs(independent-result['amplitude_orders_au'][:,:,0])))
    if error>2e-12:raise AssertionError(f'independent SAM contraction error {error}')
    zpi=sam_vpt2_wavefunction(fi,(0,0,0)).energy_orders_cm.sum()
    zpf=sam_vpt2_wavefunction(ff,(0,0,0)).energy_orders_cm.sum()
    report=dict(schema='matrix.sati.h2o_ionization_vpt2_qualification.v1',method='B3LYP/6-31+G(d)',
        sources=dict(h2o=pi,h2o_plus=pf), harmonic_frequencies_cm=dict(h2o=fi.frequencies_cm,h2o_plus=ff.frequencies_cm),
        GDV_full_anharmonic_fundamentals_cm=dict(h2o=di.anharmonic_frequencies_cm,h2o_plus=df.anharmonic_frequencies_cm),
        potential_only_ZPE_cm=dict(h2o=zpi,h2o_plus=zpf),
        independent_check=dict(method='12-point tensor Gauss-Hermite integration of sparse corrected wavefunctions',
            points=12**3,maximum_amplitude_order_error=error,passed=True),
        result=result,scope='GDV rectilinear quartic potential only; Coriolis/rovibrational kinetic terms from GDV are not included; no equivalence of GDV total anharmonic energies or absolute photoionization cross sections claimed')
    (ROOT/'qualification.json').write_text(json.dumps(vibronic_json_value(report),indent=2,allow_nan=False)+'\n')
    for state,harm,anh,positive in zip(states,result['strength_orders_au2'][:,0],result['strengths_au2'],result['positive_completed_strengths_au2'],strict=True):
        print(state,'harmonic FC',f'{harm:.8f}','VPT2 order2',f'{anh:.8f}','positive completion',f'{positive:.8f}')
    print('independent amplitude error',error)


if __name__=='__main__':main()
