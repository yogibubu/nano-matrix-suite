"""Opt-in full-space sTDA response with invariant shift choices.

The smooth full-subspace average already used by the native derivative route
is the default here. Degenerate-block averaging is a fixed-geometry control,
not a differentiable polarizability surface across symmetry breaking. Complete
configuration rectangles avoid basis-dependent secondary-space selection.
The published/default sTDA route is unchanged.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from .response_embedding import TDAResponseModel, _real_array

HARTREE_EV = 27.211386245988


def _energy_groups(energies, tolerance):
    groups=[]
    for index in np.argsort(energies):
        if not groups or energies[index]-energies[groups[-1][0]]>tolerance:
            groups.append([int(index)])
        else:
            groups[-1].append(int(index))
    return groups


def degeneracy_averaged_shift(exchange_diagonal_hartree, occupied_energies_hartree,
                              virtual_energies_hartree, *, tolerance_hartree=1e-7):
    """Return a scalar shift on each complete degenerate product subspace.

    The tolerance groups numerical eigenvalue splittings, not physical poles.
    For exactly degenerate orbitals the resulting operator is invariant under
    arbitrary occupied/virtual rotations. No orbital energy is changed.
    """
    eo=_real_array(occupied_energies_hartree,1,'occupied energies')
    ev=_real_array(virtual_energies_hartree,1,'virtual energies')
    diagonal=_real_array(exchange_diagonal_hartree,1,'Coulomb diagonal')
    if not len(eo) or not len(ev) or len(diagonal)!=len(eo)*len(ev):
        raise ValueError('the shift requires a complete configuration rectangle')
    if not np.isfinite(tolerance_hartree) or tolerance_hartree<0:
        raise ValueError('degeneracy tolerance must be finite and nonnegative')
    if np.any(diagonal<0):raise ValueError('Coulomb diagonal must be nonnegative')
    values=diagonal.reshape(len(eo),len(ev)).copy()
    for occupied in _energy_groups(eo,tolerance_hartree):
        for virtual in _energy_groups(ev,tolerance_hartree):
            block=np.ix_(occupied,virtual)
            values[block]=values[block].mean()
    return (.5/HARTREE_EV)/(1+(values.ravel()/(.1/HARTREE_EV))**4)


def subspace_average_shift(exchange_diagonal_hartree):
    """Existing native full-rectangle average: smooth and rotation invariant."""
    diagonal=_real_array(exchange_diagonal_hartree,1,'Coulomb diagonal')
    if not len(diagonal) or np.any(diagonal<0):raise ValueError('a nonempty nonnegative Coulomb diagonal is required')
    value=(.5/HARTREE_EV)/(1+(diagonal.mean()/(.1/HARTREE_EV))**4)
    return np.full_like(diagonal,value)


@dataclass(frozen=True)
class DiagonalLowRankTDA:
    """Positive operator diag(D)+U U.T and physical singlet dipole vertices.

    D is in hartree and U in sqrt(hartree). Complex polarizabilities use the
    exact Woodbury resolvent; this model does not diagonalize all excitations.
    """
    diagonal_hartree: np.ndarray
    factors_sqrt_hartree: np.ndarray
    dipole_vertices_au: np.ndarray

    def __post_init__(self):
        d=_real_array(self.diagonal_hartree,1,'diagonal')
        u=_real_array(self.factors_sqrt_hartree,2,'Coulomb factors')
        v=_real_array(self.dipole_vertices_au,2,'dipole vertices')
        if not len(d) or np.any(d<=0):raise ValueError('positive orbital gaps plus shifts are required')
        if u.shape[0]!=len(d) or v.shape!=(len(d),3):raise ValueError('response arrays have incompatible dimensions')
        object.__setattr__(self,'diagonal_hartree',d)
        object.__setattr__(self,'factors_sqrt_hartree',u)
        object.__setattr__(self,'dipole_vertices_au',v)

    def to_dense(self):
        matrix=self.factors_sqrt_hartree@self.factors_sqrt_hartree.T
        matrix.flat[::len(matrix)+1]+=self.diagonal_hartree
        return TDAResponseModel(matrix,self.dipole_vertices_au)

    def polarizability(self,photon_energy_hartree,damping_hartree):
        omega=np.asarray(photon_energy_hartree,dtype=float)
        if not np.all(np.isfinite(omega)) or np.any(omega<0):raise ValueError('photon energies must be finite and nonnegative')
        if not np.isfinite(damping_hartree) or damping_hartree<=0:raise ValueError('positive damping is required')
        u=self.factors_sqrt_hartree;v=self.dipole_vertices_au;identity=np.eye(u.shape[1])
        result=np.zeros((omega.size,3,3),complex)
        for index,value in enumerate(omega.ravel()):
            z=value+1j*damping_hartree
            for sign in (-1,1):
                diagonal=self.diagonal_hartree+sign*z
                du=u/diagonal[:,None];dv=v/diagonal[:,None]
                solution=dv-du@np.linalg.solve(identity+u.T@du,u.T@dv)
                result[index]+=v.T@solution
        return result.reshape(omega.shape+(3,3))


@dataclass(frozen=True)
class InvariantSTDAReference:
    model: object
    occupied_orbitals: np.ndarray
    virtual_orbitals: np.ndarray
    shift_hartree: np.ndarray
    degeneracy_tolerance_hartree: float
    shift_model: str

    def dense_model(self):
        return self.model.to_dense() if isinstance(self.model,DiagonalLowRankTDA) else self.model

    def polarizability(self,energy,damping):
        if isinstance(self.model,DiagonalLowRankTDA):return self.model.polarizability(energy,damping)
        return self.model.solve().polarizability(energy,damping)


def full_space_stda_reference(state, *, spectral_range_ev=18., screened_attraction=0.,
                              repulsion_scale=1., degeneracy_tolerance_hartree=1e-7,
                              shift_model="subspace_average"):
    """Build the opt-in native-orbital response without secondary downfolding.

    Zero attraction uses a low-rank Coulomb resolvent. A nonzero screened
    attraction retains the same native J/K kernels in an explicit TDA matrix.
    The empirical shift and its degeneracy averaging remain unscaled.
    """
    from . import stda
    from .tda_two_photon import molecular_dipole_mo
    if shift_model not in {'subspace_average','degeneracy_average'}:raise ValueError('unknown invariant shift model')
    if state.reference_kind!='restricted-closed-shell':raise ValueError('a restricted closed-shell reference is required')
    if not np.isfinite(spectral_range_ev) or spectral_range_ev<=0:raise ValueError('positive spectral range is required')
    if any(not np.isfinite(x) or x<0 for x in (screened_attraction,repulsion_scale,degeneracy_tolerance_hartree)):
        raise ValueError('interaction scales and degeneracy tolerance must be finite and nonnegative')
    occupation=state.alpha_occupations+state.beta_occupations
    if np.any((occupation>1e-8)&(abs(occupation-2)>1e-8)):raise ValueError('fractional occupations are not supported')
    occupied=np.flatnonzero(occupation>1.99);virtual=np.flatnonzero(occupation<.01);energy=state.orbital_energies_hartree
    if not len(occupied) or not len(virtual):raise ValueError('occupied and virtual orbitals are both required')
    width=2.8*spectral_range_ev/HARTREE_EV
    def retain_multiplets(indices,mask):
        keep=[]
        for group in _energy_groups(energy[indices],degeneracy_tolerance_hartree):
            if np.any(mask[group]):keep.extend(indices[group])
        return np.sort(keep).astype(int)
    occupied=retain_multiplets(occupied,energy[occupied]>energy[virtual].min()-width)
    if not len(occupied):raise ValueError('no occupied orbitals survive the response window')
    virtual=retain_multiplets(virtual,energy[virtual]<energy[occupied].max()+width)
    lowdin=stda._lowdin_coefficients(state)
    i=np.repeat(occupied,len(virtual));a=np.tile(virtual,len(occupied));natom=len(state.atomic_numbers)
    q=np.empty((len(i),natom))
    for atom in range(natom):
        block=lowdin[state.ao_atom==atom];q[:,atom]=np.sum(block[:,i]*block[:,a],axis=0)
    hardness=stda.grimme_stda_atomic_hardnesses()[state.atomic_numbers-1]
    mean=.5*(hardness[:,None]+hardness[None,:]);distance=np.linalg.norm(state.coordinates_bohr[:,None]-state.coordinates_bohr[None,:],axis=2)
    gamma=1/np.sqrt(distance**2+mean**(-2));values,vectors=eigh(gamma)
    if values[0]<=0:raise ValueError('the screened Coulomb metric is not positive')
    root=(vectors*np.sqrt(values))@vectors.T
    coulomb_diagonal=np.sum((q@gamma)*q,axis=1)
    shift=(subspace_average_shift(coulomb_diagonal) if shift_model=="subspace_average" else degeneracy_averaged_shift(coulomb_diagonal,energy[occupied],energy[virtual],tolerance_hartree=degeneracy_tolerance_hartree))
    vertices=np.sqrt(2)*molecular_dipole_mo(state)[:,i,a].T
    model=DiagonalLowRankTDA(energy[a]-energy[i]+shift,np.sqrt(2*repulsion_scale)*q@root,vertices)
    if screened_attraction:
        qij=stda._pair_populations(lowdin,state.ao_atom,occupied);qab=stda._pair_populations(lowdin,state.ao_atom,virtual)
        gamma_j=1/(distance**4+(.5*mean)**(-4))**.25
        direct=(qij.reshape(-1,natom)@gamma_j)@qab.reshape(-1,natom).T
        direct=direct.reshape(len(occupied),len(occupied),len(virtual),len(virtual)).transpose(0,2,1,3).reshape(len(i),len(i))
        dense=model.to_dense();matrix=dense.matrix_hartree-screened_attraction*direct
        model=TDAResponseModel((matrix+matrix.T)*.5,vertices)
    return InvariantSTDAReference(model,i,a,shift,degeneracy_tolerance_hartree,shift_model)
