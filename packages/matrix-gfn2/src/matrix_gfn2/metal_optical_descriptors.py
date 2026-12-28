"""Electronic-structure descriptors for optional metal optical calibration."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from .sf_tda import HARTREE_TO_EV


@dataclass(frozen=True)
class MetalOpticalCenter:
    """d-centroid to lowest predominantly sp virtual orbital block."""
    crossover_ev: float
    occupied_d_centroid_ev: float
    sp_virtual_edge_ev: float
    d_electron_population: float
    edge_sp_character: float
    edge_orbital_count: int


def metal_optical_center(state, *, degeneracy_tolerance_hartree=1e-6):
    """Derive a center without spectral fitting, using Lowdin shell weights.

    The occupied d centroid is weighted by occupation and d population. The
    unoccupied edge is the lowest degenerate orbital block whose average sp
    character is at least one half. Degenerate blocks are treated together so
    that orbital rotations within those blocks cannot change the criterion.
    The returned energy separation is invariant under a common energy shift.
    """
    if not np.isfinite(degeneracy_tolerance_hartree) or degeneracy_tolerance_hartree<=0:
        raise ValueError('positive finite degeneracy tolerance required')
    C=np.asarray(state.coefficients);S=np.asarray(state.overlap)
    energy=np.asarray(state.orbital_energies_hartree,dtype=float)
    occupation=np.asarray(state.alpha_occupations)+np.asarray(state.beta_occupations)
    shell=np.asarray(state.ao_shell,dtype=str)
    if C.ndim!=2 or S.shape!=(C.shape[0],C.shape[0]) or len(energy)!=C.shape[1] or len(shell)!=C.shape[0] or occupation.shape!=energy.shape:
        raise ValueError('incompatible orbital state shapes')
    if not all(np.all(np.isfinite(v)) for v in (C,S,energy,occupation)):
        raise ValueError('nonfinite orbital state')
    if np.any(np.diff(energy)<0) or np.any(occupation<0):
        raise ValueError('ordered orbital energies and nonnegative occupations required')
    values,vectors=eigh(S,check_finite=False)
    if values.min()<=0:raise ValueError('positive definite overlap required')
    lowdin=(vectors*np.sqrt(values))@vectors.conj().T@C
    gram=lowdin.conj().T@lowdin
    if np.max(abs(gram-np.eye(len(energy))))>1e-6:
        raise ValueError('orbitals are not orthonormal in the AO metric')
    d=abs(lowdin[np.char.endswith(shell,'d')])**2
    sp=abs(lowdin[np.char.endswith(shell,'s')|np.char.endswith(shell,'p')])**2
    d_weight=d.sum(axis=0);sp_weight=sp.sum(axis=0)
    occupied=occupation>1e-8
    population=float(np.sum(occupation[occupied]*d_weight[occupied]))
    if population<=1e-10:raise ValueError('no occupied d character')
    centroid=float(np.sum(occupation[occupied]*d_weight[occupied]*energy[occupied])/population)
    virtual=np.flatnonzero(occupation<1e-8)
    start=0
    while start<len(virtual):
        end=start+1
        while end<len(virtual) and energy[virtual[end]]-energy[virtual[start]]<=degeneracy_tolerance_hartree:
            end+=1
        block=virtual[start:end];character=float(sp_weight[block].mean())
        if character>=.5-1e-12:
            edge=float(energy[block].mean());gap=(edge-centroid)*HARTREE_TO_EV
            if gap<=0:raise ValueError('nonpositive d-to-sp separation')
            return MetalOpticalCenter(float(gap),centroid*HARTREE_TO_EV,edge*HARTREE_TO_EV,population,character,len(block))
        start=end
    raise ValueError('no predominantly sp virtual orbital block')
