"""Occupation-weighted singlet sTDA for a stationary finite-temperature reference.

Each ordered transition i -> a carries sqrt((n_i-n_a)/2), where n denotes
spin-summed occupations. Integer closed shells recover the ordinary singlet
matrix and dipole vertices exactly. The same positive occupation weights act
on both sides of the interaction matrix and on the optical vertices.
"""
from dataclasses import dataclass
import numpy as np
from . import stda
from .sf_tda import HARTREE_TO_EV,grimme_stda_atomic_hardnesses
from .tda_two_photon import molecular_dipole_mo


@dataclass(frozen=True)
class EnsembleSTDAMatrix:
    matrix_hartree: np.ndarray
    dipole_vertices_au: np.ndarray
    occupied_orbitals: np.ndarray
    virtual_orbitals: np.ndarray
    occupation_weights: np.ndarray
    primary_count: int
    secondary_count: int


def ensemble_stda_matrix(state, *, attraction_multiplier=1., repulsion_multiplier=1.,
                         spectral_range_ev=18., perturbative_threshold_hartree=1e-4,
                         occupation_tolerance=1e-8, maximum_gap_ev=None):
    """Assemble the complete selected matrix; no roots are removed or shifted.

    The native xTB diagonal term and secondary-space correction are retained.
    Population-zero transitions carry no response and are excluded before the
    standard energy/perturbative selection. Ground-state orbitals are unchanged.
    """
    scalars=(attraction_multiplier,repulsion_multiplier,spectral_range_ev,
             perturbative_threshold_hartree,occupation_tolerance)
    if not np.isfinite(scalars).all() or min(scalars)<=0 or occupation_tolerance>=1:
        raise ValueError('Require positive finite interactions, thresholds and range')
    occupation=np.asarray(state.alpha_occupations+state.beta_occupations,float)
    if np.min(occupation)<-1e-8 or np.max(occupation)>2+1e-8:
        raise ValueError('Spin-summed occupations must lie between zero and two')
    energies=np.asarray(state.orbital_energies_hartree,float)
    occ=np.flatnonzero(occupation>occupation_tolerance)
    virt=np.flatnonzero(occupation<2-occupation_tolerance)
    width=2.8*spectral_range_ev/HARTREE_TO_EV
    occ=occ[energies[occ]>energies[virt].min()-width]
    virt=virt[energies[virt]<energies[occ].max()+width]
    io=np.repeat(occ,len(virt));va=np.tile(virt,len(occ))
    difference=occupation[io]-occupation[va]
    allowed=np.flatnonzero((difference>occupation_tolerance)&(energies[va]>=energies[io]-1e-12))
    io=io[allowed];va=va[allowed];weights=np.sqrt(difference[allowed]/2.)
    if maximum_gap_ev is not None:
        if not np.isfinite(maximum_gap_ev) or maximum_gap_ev<=0:raise ValueError('Require a positive gap screening range')
        keep=(energies[va]-energies[io])*HARTREE_TO_EV<=maximum_gap_ev
        io=io[keep];va=va[keep];weights=weights[keep]
    occ=np.unique(io);virt=np.unique(va)
    oi=np.searchsorted(occ,io);vi=np.searchsorted(virt,va)
    lowdin=stda._lowdin_coefficients(state);natom=len(state.atomic_numbers)
    qia=np.empty((len(io),natom))
    for atom in range(natom):
        block=lowdin[state.ao_atom==atom]
        qia[:,atom]=np.sum(block[:,io]*block[:,va],axis=0)*weights
    qij=stda._pair_populations(lowdin,state.ao_atom,occ)
    qab=stda._pair_populations(lowdin,state.ao_atom,virt)
    hardness=grimme_stda_atomic_hardnesses()[state.atomic_numbers-1]
    average=.5*(hardness[:,None]+hardness[None,:])
    distance=np.linalg.norm(state.coordinates_bohr[:,None]-state.coordinates_bohr[None,:],axis=2)
    gj=(distance**4+(.5*average)**-4)**(-.25)*attraction_multiplier
    gk=(distance**2+average**-2)**(-.5)
    matrix=(qia@gk)@qia.T
    strength=matrix.diagonal().copy();matrix*=2*repulsion_multiplier
    # BLAS forms the original Cartesian-product direct kernel. Chunked
    # extraction applies the occupation factors without another full matrix.
    direct=((qij.reshape(-1,natom)@gj)@qab.reshape(-1,natom).T)
    direct=direct.reshape(len(occ),len(occ),len(virt),len(virt))
    for start in range(0,len(io),128):
        stop=min(start+128,len(io))
        block=direct[oi[start:stop,None],oi[None,:],vi[start:stop,None],vi[None,:]]
        matrix[start:stop]-=block*weights[start:stop,None]*weights[None,:]
    del direct
    gaps=energies[va]-energies[io]
    diagonal=gaps+matrix.diagonal()+(.5/HARTREE_TO_EV)/(1+(strength/(.1/HARTREE_TO_EV))**4)
    primary=np.flatnonzero(diagonal<=spectral_range_ev/HARTREE_TO_EV)
    secondary=np.flatnonzero(diagonal>spectral_range_ev/HARTREE_TO_EV)
    if len(primary)==0:raise ValueError('No primary finite-occupation configurations')
    perturbation=matrix[np.ix_(secondary,primary)]**2
    perturbation/=diagonal[secondary,None]-diagonal[primary]+1e-10
    keep=perturbation.sum(axis=1)>perturbative_threshold_hartree
    selected=np.r_[primary,secondary[keep]]
    final=np.asfortranarray(matrix[np.ix_(selected,selected)]);del matrix
    selected_diagonal=diagonal[selected].copy()
    selected_diagonal[:len(primary)]-=perturbation[~keep].sum(axis=0)
    np.fill_diagonal(final,selected_diagonal)
    dipole=molecular_dipole_mo(state)
    vertices=np.sqrt(2.)*dipole[:,io[selected],va[selected]].T*weights[selected,None]
    return EnsembleSTDAMatrix(final,vertices,io[selected],va[selected],weights[selected],len(primary),int(keep.sum()))
