"""Fixed-temperature molecular data and reusable sparse pressure-scan structure."""
import numpy as np
from scipy.sparse import csc_matrix
from .network import ChemicalMasterEquation
from .source_response import ConstrainedSourceSolver


class PreparedPressureScan:
    """Share one molecular measure and a bath generator per unit pressure.

    The bath must scale linearly with pressure at the declared fixed
    temperature. A changed temperature, grain grid or collision law requires
    a new preparation; numerical LU factors are never reused across pressures.
    """

    def __init__(self, chemical, bath_per_pressure):
        self.chemical = chemical
        bath = csc_matrix(bath_per_pressure, copy=True)
        if bath.shape != chemical.generator.shape or not np.all(np.isfinite(bath.data)):
            raise ValueError("finite bath generator matching the molecular grid required")
        bath.sort_indices()
        offsets = np.r_[0,np.cumsum([b.size for b in chemical.blocks])]
        labels = np.repeat(np.arange(len(chemical.blocks)),np.diff(offsets))
        edge = bath.tocoo()
        if np.any(edge.data[labels[edge.row]!=labels[edge.col]] != 0):
            raise ValueError("the collision bath must not transfer population between chemical wells")
        scale = max(float(np.max(abs(bath.data),initial=0)),np.finfo(float).tiny)
        if np.max(abs(np.asarray(bath.sum(axis=0)).ravel()),initial=0)>1e-10*scale:
            raise ValueError("the collision bath must conserve population")
        chem = csc_matrix(chemical.generator)
        # A fixed union pattern survives numerical cancellation at particular
        # pressures. Only its data vector is allocated for a new condition.
        pattern = abs(bath) + abs(chem)
        pattern.sort_indices()
        self.indices, self.indptr = pattern.indices.copy(), pattern.indptr.copy()
        self.shape = pattern.shape
        self.bath_data = np.zeros(pattern.nnz)
        positions = []
        for j in range(self.shape[1]):
            start, stop = self.indptr[j:j+2]
            rows = self.indices[start:stop]
            a,b = bath.indptr[j:j+2]
            self.bath_data[start+np.searchsorted(rows,bath.indices[a:b])] = bath.data[a:b]
            a,b = chem.indptr[j:j+2]
            positions.extend(start+np.searchsorted(rows,chem.indices[a:b]))
        self.chemical_positions = np.asarray(positions, dtype=self.indices.dtype)
        self.chemical_values = chem.data
        self.ordering_cache = SparseOrderingCache()

    def equation(self, pressure):
        if not np.isfinite(pressure) or pressure < 0:
            raise ValueError("finite nonnegative pressure required")
        data = self.bath_data * pressure
        data[self.chemical_positions] += self.chemical_values
        matrix = csc_matrix((data,self.indices,self.indptr),shape=self.shape,copy=False)
        return ChemicalMasterEquation(self.chemical.blocks,matrix,self.chemical.sink_rates,self.chemical.temperature_K)

    def solver(self, pressure, *, reuse_ordering=True):
        return ConstrainedSourceSolver(self.equation(pressure),
                                       ordering_cache=self.ordering_cache if reuse_ordering else None)


class SparseOrderingCache:
    """Reuse the column ordering only after exact sparse-pattern validation.

    SciPy SuperLU does not expose complete symbolic-factorization reuse.
    Numeric factors and row pivots are recomputed for every new matrix.
    """

    def __init__(self):
        self.indices = self.indptr = self.order = None
        self.hits = self.misses = 0

    def get(self, matrix):
        if (self.indices is not None and np.array_equal(matrix.indices,self.indices)
                and np.array_equal(matrix.indptr,self.indptr)):
            self.hits += 1
            return self.order
        self.misses += 1
        return None

    def remember(self, matrix, factor):
        self.indices = matrix.indices.copy()
        self.indptr = matrix.indptr.copy()
        self.order = np.argsort(factor.perm_c)
