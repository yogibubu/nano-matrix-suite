"""Local linear diabatic coupling with qualified adiabatic DVR potentials.

The off-diagonal element is specified by the reference electronic calculation.
It is not fitted. Diagonal elements are reconstructed on the branch fixed at
the reference; inserting the adiabatic energies on those diagonals would count
the same interaction twice. No constant derivative coupling is assumed.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from .analytic_surface import AnalyticSurface,POLICY_ID,POLICY_SHA256
from .even_spectral_pair import EvenSpectralPair


def squared_gap_range(model):
    coefficients=np.zeros(max(t[0] for t in model.terms)+1)
    for value,term in zip(model.coefficients,model.terms):coefficients[term[0]]=value
    roots=np.polynomial.chebyshev.chebroots(np.polynomial.chebyshev.chebder(coefficients))
    interior=roots.real[(abs(roots.imag)<1e-10)&(abs(roots.real)<=1.)]
    values=np.polynomial.chebyshev.chebval(np.r_[-1.,interior,1.],coefficients)
    return float(min(values)),float(max(values))


@dataclass(frozen=True)
class LinearDiabaticPair:
    adiabatic: EvenSpectralPair
    offsets_cm: np.ndarray
    coupling_cm_per_coordinate: float

    def qualify(self):
        offsets=np.asarray(self.offsets_cm,float);coupling=self.coupling_cm_per_coordinate
        if offsets.shape!=(2,) or not np.isfinite(offsets).all() or not np.isfinite(coupling):
            raise ValueError('two finite state energy offsets and one signed linear coupling required')
        low,high=squared_gap_range(self.adiabatic.squared_gap)
        if low<=0:raise ValueError('positive adiabatic squared gap required on the whole domain')
        delta=offsets[1]-offsets[0]
        limits=np.sqrt([low,high])+delta
        if limits[0]<=0<=limits[1]:
            raise ValueError('shifted adiabatic branches cannot cross in this qualified two-state reconstruction')
        minimum_gap=float(min(abs(limits)))
        model=self.adiabatic.squared_gap
        extent=float(max(abs(model.center[0]-model.scale[0]),abs(model.center[0]+model.scale[0])))
        bound=minimum_gap**2-4*coupling**2*extent**2
        if bound<=0:
            raise ValueError('linear coupling is not certified compatible with the supplied adiabatic gap over the complete DVR domain')
        return dict(shifted_gap_range_cm=limits.tolist(),
            minimum_diabatic_discriminant_bound_cm2=float(bound),
            bound='global polynomial gap extrema minus maximum squared linear coupling',
            coupling_fitted=False,derivative_coupling_assumed_constant=False)

    def evaluate(self,coordinates):
        self.qualify()
        q=np.asarray(coordinates,float).reshape(-1)
        adiabatic=self.adiabatic.evaluate(q)+self.offsets_cm
        gap=adiabatic[:,1]-adiabatic[:,0]
        discriminant=gap**2-4*(self.coupling_cm_per_coordinate*q)**2
        if np.any(discriminant<=0):raise ValueError('no real diagonal diabatic reconstruction; clipping is forbidden')
        difference=np.sign(gap)*np.sqrt(discriminant)
        trace=adiabatic.sum(axis=1)
        result=np.zeros((len(q),2,2))
        result[:,0,0]=(trace-difference)/2;result[:,1,1]=(trace+difference)/2
        result[:,0,1]=result[:,1,0]=self.coupling_cm_per_coordinate*q
        return result


def read_qualified_pair(receipt_path,receipt_sha256):
    path=Path(receipt_path);raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=receipt_sha256:raise ValueError('adiabatic-pair receipt fingerprint differs')
    receipt=json.loads(raw)
    if receipt['status']!='fit_validated' or receipt['family']!='even_spectral_pair':
        raise ValueError('qualified analytic adiabatic-pair input required')
    artifact=Path(receipt['artifact']);raw=artifact.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=receipt['artifact_sha256']:raise ValueError('adiabatic-pair coefficient fingerprint differs')
    with np.load(artifact,allow_pickle=False) as d:
        common=dict(terms=tuple(map(tuple,d['terms'])),center=d['center'],scale=d['scale'],family='even_chebyshev')
        pair=EvenSpectralPair(AnalyticSurface(d['trace_coefficients'],**common),
            AnalyticSurface(d['gap_squared_coefficients'],**common))
        origin=float(d['energy_origin_cm'])
    return pair,origin


def run_linear_diabatic_pair_request(request_path):
    path=Path(request_path).resolve();raw=path.read_bytes();r=json.loads(raw)
    source=r['source_pair_result'];pair,origin=read_qualified_pair(source['path'],source['sha256'])
    for key in ('coordinate_basis_id','electronic_gauge_id'):
        if not isinstance(r[key],str) or not r[key]:raise ValueError('identified nuclear and electronic gauges required')
    if len(r['state_labels'])!=2 or len(set(r['state_labels']))!=2:raise ValueError('two ordered state labels required')
    model=LinearDiabaticPair(pair,np.asarray(r['energy_offsets_cm'],float)+origin,
        float(r['linear_coupling_cm_per_coordinate']))
    audit=model.qualify();q=np.asarray(r['grid_axes'][0],float)
    if len(r['grid_axes'])!=1 or q.ndim!=1 or len(q)<2 or np.any(np.diff(q)<=0):
        raise ValueError('one explicit increasing analytic DVR grid required')
    h=model.evaluate(q);expected=np.sort(pair.evaluate(q)+model.offsets_cm,axis=1)
    error=float(np.max(abs(np.linalg.eigvalsh(h)-expected)))
    out=(path.parent/r['output_directory']).resolve();out.mkdir(parents=True,exist_ok=True)
    artifact=out/'linear_diabatic_pair.npz'
    np.savez_compressed(artifact,coordinates=q,potential_cm=h,adiabatic_energies_cm=expected)
    report=dict(schema='matrix.dvr.analytic_surface_result.v1',policy_id=POLICY_ID,policy_sha256=POLICY_SHA256,
        family='linear_diabatic_pair',status='potential_validated',state_labels=r['state_labels'],
        coordinate_basis_id=r['coordinate_basis_id'],electronic_gauge_id=r['electronic_gauge_id'],
        request_sha256=hashlib.sha256(raw).hexdigest(),source_pair_result=source,
        artifact=str(artifact),artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        audit=audit,eigenvalue_reconstruction_error_cm=error,
        source_adiabatic_coupling_counted_again=False,new_QM_jobs=0,
        scope='linear-coupling potential only; kinetic, optical and thermal spectral qualification remain separate')
    target=out/'analytic_surface_result.json';target.write_text(json.dumps(report,indent=2)+'\n')
    return target
