"""Spatial quantum optical response, shared by saved DFT and resident MOUSE data.

All coordinates, moments and operators use atomic units in one Cartesian frame.
A retained orbital reference is required; this module never starts an SCF.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .multipolar_field import atomic_multipole_field

FIELD_SCHEMA='matrix.trinity.quantum_field_response.v1'
SERS_SCHEMA='matrix.trinity.quantum_spatial_sers.v1'


def induced_density_diagnostics(density,overlap,first_moments,sites_bohr,
        charges,dipoles_bohr,*,optical_column=None):
    """Check atomic moments against the full AO dipole, including off-diagonals.

    The reconstruction identity and optical-tensor consistency are separate
    checks. No Cartesian component is assumed to vanish by symmetry. A single
    source sector can omit optical_column; a complete tensor supplies its
    corresponding full Cartesian column.
    """
    d=np.asarray(density);s=np.asarray(overlap);r=np.asarray(first_moments)
    x=np.asarray(sites_bohr);q=np.asarray(charges);mu=np.asarray(dipoles_bohr)
    if (d.ndim!=2 or d.shape[0]!=d.shape[1] or s.shape!=d.shape
            or r.shape!=(3,*d.shape) or x.ndim!=2 or x.shape[1]!=3
            or q.shape!=(len(x),) or mu.shape!=(len(x),3)
            or not all(np.isfinite(v).all() for v in (d,s,r,x,q,mu))):
        raise ValueError('Incompatible finite density, moment or atomic arrays')
    ao=-np.einsum('xpq,pq->x',r,d)
    atomic=np.sum(x*q[:,None]+mu,axis=0)
    optical=0.
    if optical_column is not None:
        column=np.asarray(optical_column)
        if column.shape!=(3,) or not np.isfinite(column).all():
            raise ValueError('Optical dipole requires the full Cartesian column')
        optical=float(abs(ao-column).max())
    return dict(charge_closure=float(abs(q.sum())),
        charge_operator_closure=float(abs(q.sum()+np.einsum('pq,pq->',d,s))),
        dipole_closure=float(abs(atomic-ao).max()),optical_closure=optical,
        ao_dipole=ao,atomic_dipole=atomic)


@dataclass(frozen=True)
class QuantumFieldModel:
    response: object
    coefficients: np.ndarray
    occupied: np.ndarray
    virtual: np.ndarray
    occupation_weights: np.ndarray
    overlap: np.ndarray
    first_moments: np.ndarray
    second_moments: np.ndarray
    sites_bohr: np.ndarray
    orbital_atom: np.ndarray
    exact_field_operators: np.ndarray | None = None

    def fields(self, photon_hartree, damping_hartree, probes_bohr):
        """Return three incident channels at every frequency and requested point.

        Cumulative atomic moments reuse the existing MOUSE operator map. The
        induced density and every optical channel have identical pole weights.
        """
        from matrix_gfn2.multipole import cumulative_atomic_multipoles
        omega=np.atleast_1d(np.asarray(photon_hartree,float))
        probes=np.atleast_2d(np.asarray(probes_bohr,float))
        c=np.asarray(self.coefficients,float)
        io=np.asarray(self.occupied);va=np.asarray(self.virtual)
        weights=np.asarray(self.occupation_weights,float)
        sites=np.asarray(self.sites_bohr,float)
        nao,nmo=c.shape
        if (io.dtype.kind not in 'iu' or va.dtype.kind not in 'iu' or io.ndim!=1 or va.shape!=io.shape
                or weights.shape!=io.shape or np.any(weights<=0) or np.any(weights>1)
                or np.any(io<0) or np.any(va<0) or np.any(io>=nmo) or np.any(va>=nmo)
                or probes.ndim!=2 or probes.shape[1]!=3 or sites.ndim!=2 or sites.shape[1]!=3
                or self.overlap.shape!=(nao,nao) or self.first_moments.shape!=(3,nao,nao)
                or self.second_moments.shape!=(3,3,nao,nao)
                or self.orbital_atom.shape!=(nao,)):
            raise ValueError('Incompatible orbital, configuration, operator or Cartesian dimensions')
        if not all(np.isfinite(v).all() for v in (c,weights,sites,probes,self.overlap,self.first_moments,self.second_moments)):
            raise ValueError('Quantum field arrays must be finite')
        if np.any(self.orbital_atom<0) or np.any(self.orbital_atom>=len(sites)):
            raise ValueError('AO atom indices lie outside the supplied sites')
        amplitudes=self.response.configuration_response(omega,damping_hartree)
        alpha=self.response.polarizability(omega,damping_hartree)
        if amplitudes.shape!=(len(omega),len(io),3):raise ValueError('Incomplete Cartesian source coverage')
        exact=None if self.exact_field_operators is None else np.asarray(self.exact_field_operators,float)
        if exact is not None and (exact.shape!=(len(probes),3,nao,nao) or not np.isfinite(exact).all()):
            raise ValueError('Exact field operators require probe x Cartesian x AO x AO')
        q_all=[];mu_all=[];theta_all=[];cd=[];cdq=[];ef=[]
        charge_error=0.;dipole_error=0.;optical_error=0.
        for number in range(len(omega)):
            qs=[];mus=[];ths=[];cs=[];cqs=[];es=[]
            for axis in range(3):
                half=(c[:,io]*(amplitudes[number,:,axis]*weights))@c[:,va].T/np.sqrt(2.)
                density=half+half.T
                re=cumulative_atomic_multipoles(density.real,self.overlap,self.first_moments,
                    self.second_moments,sites,self.orbital_atom,np.zeros(len(sites)))
                im=cumulative_atomic_multipoles(density.imag,self.overlap,self.first_moments,
                    self.second_moments,sites,self.orbital_atom,np.zeros(len(sites)))
                q=re.charges+1j*im.charges
                mu=re.dipoles_bohr+1j*im.dipoles_bohr
                th=re.quadrupoles_bohr2+1j*im.quadrupoles_bohr2
                check=induced_density_diagnostics(density,self.overlap,self.first_moments,
                    sites,q,mu,optical_column=alpha[number,:,axis])
                charge_error=max(charge_error,check['charge_closure'],check['charge_operator_closure'])
                dipole_error=max(dipole_error,check['dipole_closure'])
                optical_error=max(optical_error,check['optical_closure'])
                cs.append(np.eye(3)[:,axis]+atomic_multipole_field(probes,sites,q,mu))
                cqs.append(np.eye(3)[:,axis]+atomic_multipole_field(probes,sites,q,mu,th))
                if exact is not None:
                    es.append(np.eye(3)[:,axis]+np.einsum('pkij,ji->pk',exact,density))
                qs.append(q);mus.append(mu);ths.append(th)
            q_all.append(qs);mu_all.append(mus);theta_all.append(ths)
            cd.append(np.stack(cs,axis=-1));cdq.append(np.stack(cqs,axis=-1))
            if exact is not None:ef.append(np.stack(es,axis=-1))
        if charge_error>1e-7 or dipole_error>1e-6*max(1.,float(abs(alpha).max())):
            raise ValueError('Induced density violates charge or dipole closure')
        if optical_error>1e-6*max(1.,float(abs(alpha).max())):
            raise ValueError('Induced AO dipole and optical tensor are inconsistent')
        center=sites.mean(axis=0);v=probes-center;r=np.linalg.norm(v,axis=1)
        if np.any(r<1e-10):raise ValueError('A total-dipole probe coincides with the particle center')
        green=3*v[:,:,None]*v[:,None,:]/r[:,None,None]**5-np.eye(3)/r[:,None,None]**3
        fields={'total_dipole':np.eye(3)+np.einsum('pij,wjk->wpik',green,alpha),
                'charge_dipole':np.array(cd),'charge_dipole_quadrupole':np.array(cdq)}
        if exact is not None:fields['exact_density']=np.array(ef)
        return dict(fields=fields,polarizability_bohr3=alpha,charges=np.array(q_all),
                    dipoles_bohr=np.array(mu_all),quadrupoles_bohr2=np.array(theta_all),
                    charge_closure=charge_error,dipole_closure=dipole_error,
                    optical_closure=optical_error)


def mouse_field_model(state,parameters,*,approximation='full'):
    """Use a converged MOUSE state and its ordinary optical-response API."""
    from matrix_gfn2.optical_response import molecular_optical_response
    from matrix_gfn2.optical_residue_scaling import EnergySeparatedDipoleScaling
    from matrix_gfn2.basis import atomic_multipole_integrals
    from matrix_gfn2.tda_two_photon import _cartesian_basis_functions
    p=parameters['physical']
    response=molecular_optical_response(state,approximation=approximation,
        attraction_multiplier=p['attraction'],repulsion_multiplier=p['repulsion'],
        dipole_scaling=EnergySeparatedDipoleScaling(**parameters['optical']))
    raw=atomic_multipole_integrals(_cartesian_basis_functions(state))
    t=state.basis.spherical_to_cartesian
    first=np.einsum('pi,xpq,qj->xij',t,raw[1],t,optimize=True)
    second=np.einsum('pi,xypq,qj->xyij',t,raw[2],t,optimize=True)
    selection=response.selection
    return QuantumFieldModel(response,state.coefficients,selection.occupied_orbitals,
        selection.virtual_orbitals,selection.occupation_weights,state.overlap,first,second,
        state.coordinates_bohr,state.ao_atom)


def saved_quantum_field_model(data,*,approximation='full',checkpoint=None):
    """Read explicit, complete Cartesian saved quantum operators in atomic units.

    dipole_vertices_au contains physical electronic singlet vertices including
    sqrt(2). All archives must use the same selected configuration ordering.
    """
    from matrix_gfn2.optical_response import FullOpticalResponseModel,MolecularOpticalResponse
    from matrix_gfn2.response_embedding import TDAResponseModel
    if str(np.asarray(data['tensor_coverage']).item())!='complete_cartesian':
        raise ValueError('A partial symmetry sector requires a separately qualified expansion')
    if approximation=='full':
        model=FullOpticalResponseModel(data['a_hartree'],data['b_hartree'],data['dipole_vertices_au'])
        if checkpoint is not None:
            checkpoint=Path(checkpoint)
            if (checkpoint/'checkpoint.json').exists():model.restore_checkpoint(checkpoint)
            else:model.save_checkpoint(checkpoint)
    elif approximation=='tda':model=TDAResponseModel(data['a_hartree'],data['dipole_vertices_au'])
    else:raise ValueError('Choose tda or full response')
    response=MolecularOpticalResponse(approximation,model,None)
    return QuantumFieldModel(response,data['coefficients'],data['occupied_index'],data['virtual_index'],
        data.get('occupation_weights',np.ones(len(data['occupied_index']))),data['overlap'],
        data['first_moments'],data['second_moments'],data['sites_bohr'],data['orbital_atom'],
        data.get('exact_field_operators'))


def _pairs(value):
    array=np.asarray(value)
    return np.stack((array.real,array.imag),axis=-1).tolist()


def run_quantum_field_protocol(path,config=None):
    """KeyMaker entry: consume saved data; never submit an electronic job."""
    path=Path(path)
    if config is None:config=json.loads(path.read_text())
    if config.get('schema')!=FIELD_SCHEMA:raise ValueError('Unexpected quantum field request schema')
    if config['backend']=='saved_quantum':
        with np.load(path.parent/config['response_archive'],allow_pickle=False) as archive:
            model=saved_quantum_field_model(dict(archive),approximation=config['approximation'],
                checkpoint=None if 'checkpoint' not in config else path.parent/config['checkpoint'])
    elif config['backend']=='mouse':
        from matrix_gfn2.electronic_state import load_orbital_state
        state=load_orbital_state(path.parent/config['orbital_state'])
        parameters=json.loads((path.parent/config['parameters']).read_text())
        model=mouse_field_model(state,parameters,approximation=config['approximation'])
    else:raise ValueError('Choose a saved_quantum or mouse backend')
    wavelengths=np.asarray(config['wavelength_nm'],float)
    if wavelengths.ndim!=1 or not wavelengths.size or np.any(wavelengths<=0) or not np.isfinite(wavelengths).all():
        raise ValueError('Supply positive finite laser and Stokes wavelengths')
    result=model.fields(45.5633525316/wavelengths,float(config['damping_hartree']),config['probes_bohr'])
    return dict(schema='matrix.trinity.quantum_field_result.v1',approximation=config['approximation'],
        wavelength_nm=wavelengths.tolist(),probes_bohr=config['probes_bohr'],
        fields={key:_pairs(value) for key,value in result['fields'].items()},
        polarizability_bohr3=_pairs(result['polarizability_bohr3']),
        charges=_pairs(result['charges']),dipoles_bohr=_pairs(result['dipoles_bohr']),
        quadrupoles_bohr2=_pairs(result['quadrupoles_bohr2']),
        charge_closure=result['charge_closure'],dipole_closure=result['dipole_closure'],
        optical_closure=result['optical_closure'],new_scf=False)


def run_quantum_sers_protocol(path,config=None):
    """SERS from frequency-resolved quantum fields and supplied Raman tensors."""
    from .sers import sers_stokes_lines
    path=Path(path)
    if config is None:config=json.loads(path.read_text())
    if config.get('schema')!=SERS_SCHEMA:raise ValueError('Unexpected quantum SERS schema')
    fields=run_quantum_field_protocol(path.parent/config['field_request'])
    data=json.loads((path.parent/config['raman_tensors']).read_text())
    if data.get('schema')!='matrix.trinity.raman_tensors.v1' or data.get('units')!='angstrom^2/sqrt(amu)':
        raise ValueError('Supply the standard complex Raman tensor record')
    rows=sorted(data['modes'],key=lambda x:x['mode'])
    modes=[row['mode'] for row in rows]
    if not modes or len(set(modes))!=len(modes):raise ValueError('Raman mode IDs must be distinct')
    shifts=np.array([row['shift_cm'] for row in rows],float)
    tensors=np.array([row['tensor'] for row in rows],float)
    if tensors.shape[-1:]!=(2,):raise ValueError('Supply real/imaginary Raman pairs')
    tensors=tensors[...,0]+1j*tensors[...,1]
    laser=float(data['laser_nm'])
    expected=np.r_[laser,1e7/(1e7/laser-shifts)]
    if (len(fields['wavelength_nm'])!=len(expected)
            or not np.allclose(fields['wavelength_nm'],expected,rtol=0,atol=1e-7)):
        raise ValueError('Quantum fields must cover the laser and every individual Stokes frequency')
    def polarization(name):
        p=np.asarray(config[name],float)
        if p.shape!=(3,2) or not np.isfinite(p).all():raise ValueError('Supply three complex polarization components')
        p=p[:,0]+1j*p[:,1]
        if not np.isclose(np.vdot(p,p).real,1.,atol=1e-8):raise ValueError('Polarizations must have unit norm')
        return p
    inc,rec=polarization('incident'),polarization('reciprocal')
    npb=len(fields['probes_bohr'])
    if npb==1:
        if tensors.shape!=(len(rows),3,3):raise ValueError('Point sampling requires total Raman tensors')
        free_exc=inc;free_rec=np.broadcast_to(rec,(len(rows),3))
    else:
        if tensors.shape!=(len(rows),npb,3,3):raise ValueError('Atomic sampling requires one Raman contribution per probe')
        free_exc=np.broadcast_to(inc,(npb,3));free_rec=np.broadcast_to(rec,(len(rows),npb,3))
    temperature=float(config['temperature_k'])
    free=sers_stokes_lines(shifts,tensors,laser_nm=laser,excitation=free_exc,
                          reciprocal=free_rec,temperature_k=temperature)
    variants={}
    for key,pairs in fields['fields'].items():
        f=np.asarray(pairs);f=f[...,0]+1j*f[...,1]
        excitation=np.einsum('pij,j->pi',f[0],inc)
        reciprocal=np.einsum('npij,j->npi',f[1:],rec)
        if npb==1:excitation=excitation[0];reciprocal=reciprocal[:,0]
        lines=sers_stokes_lines(shifts,tensors,laser_nm=laser,excitation=excitation,
                               reciprocal=reciprocal,temperature_k=temperature)
        enhancement=[float(a/b) if b>0 else None
                     for a,b in zip(lines.complex_tensor,free.complex_tensor)]
        variants[key]=dict(areas=lines.complex_tensor.tolist(),
                           real_tensor_areas=lines.real_only.tolist(),enhancement=enhancement)
    return dict(schema='matrix.trinity.quantum_spatial_sers_result.v1',modes=modes,
        shifts_cm=shifts.tolist(),laser_nm=laser,metal_response_approximation=fields['approximation'],
        molecular_response_approximation=data.get('response_approximation','unspecified'),
        isolated_areas=free.complex_tensor.tolist(),variants=variants,
        charge_closure=fields['charge_closure'],dipole_closure=fields['dipole_closure'],
        optical_closure=fields['optical_closure'],new_scf=False)
