"""Analytic orientation-local exp/4/6 potentials with native scalar weights."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
from scipy.optimize import lsq_linear
from matrix_engines.capture_radial_forms import exp46_features, gaussian_power_exp_features
from matrix_engines.exppe_gaussian import BOHR_ANGSTROM
from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
from .capture_pes import FragmentAngularGramChart, LocalHermiteSurface
from .capture_local_orientation import gram_orientation_points


@dataclass
class LocalAnalyticRadialInteraction:
    electrostatic: MappedExpPEGaussianModel
    chart: FragmentAngularGramChart
    centers: np.ndarray
    widths: np.ndarray
    pivots: np.ndarray
    exponent_per_angstrom: float
    coefficients: np.ndarray
    atom_permutations: tuple
    radial_extent: float
    reference_angstrom: float = 3.
    radial_form: str = 'exp-4-6'
    gaussian_beta_per_angstrom: float = .5
    repulsion_reference_scale: float = 1.

    def __post_init__(self):
        self.centers = np.asarray(self.centers, float)
        self.widths = np.asarray(self.widths, float)
        self.pivots = np.asarray(self.pivots, int)
        self.coefficients = np.asarray(self.coefficients, float)
        self.atom_permutations = tuple(tuple(p) for p in self.atom_permutations)
        n = len(self.centers); atoms = len(self.electrostatic.atoms)
        if self.radial_form not in ('exp-4-6','exp-gaussian-powers'):
            raise ValueError('unsupported local radial form')
        terms=4 if self.radial_form=='exp-gaussian-powers' else 3
        references=np.asarray(self.reference_angstrom,float)
        if (self.radial_form=='exp-gaussian-powers' and references.shape!=(n,)):
            raise ValueError('explicit qualified vdW reference for every radial curve required')
        if not np.isfinite(references).all() or np.any(references<=0):
            raise ValueError('positive finite radial references required')
        weights=self.electrostatic.model.radial_site_weights
        sites=(len(self.electrostatic.model.atoms) if weights is None else len(weights)) if terms==4 else atoms
        if (self.centers.ndim != 2 or not n or self.widths.shape != (n,)
                or self.pivots.shape != (n, 2) or self.coefficients.shape != (n, terms)
                or not all(np.isfinite(a).all() for a in
                           (self.centers, self.widths, self.coefficients))
                or np.any(self.centers[:, 0] != 0) or np.any(self.widths <= 0)
                or np.any(self.coefficients < 0) or np.any(self.pivots < 0)
                or np.any(self.pivots >= sites) or np.any(self.pivots[:, 0] == self.pivots[:, 1])
                or not np.isfinite([self.exponent_per_angstrom, self.radial_extent, self.gaussian_beta_per_angstrom, self.repulsion_reference_scale]).all()
                or min(self.exponent_per_angstrom,self.gaussian_beta_per_angstrom,self.repulsion_reference_scale) <= 0
                or self.repulsion_reference_scale>1 or self.radial_extent < 0
                or not self.atom_permutations):
            raise ValueError('finite positive local radial design and nonnegative amplitudes required')
        identity = tuple(range(atoms)); group = set(self.atom_permutations)
        if (identity not in group or len(group) != len(self.atom_permutations)
                or any(sorted(p) != list(identity) for p in group)
                or any(tuple(p[i] for i in q) not in group for p in group for q in group)):
            raise ValueError('closed molecular atom permutation group required')
        if np.any(self.electrostatic.model.epsilon_hartree != 0):
            raise ValueError('the common Gaussian field must contain no radial pair energy')
        if self.electrostatic.model.radial_form in ('exp-4-6','exp-gaussian-powers') and (
                np.any(self.electrostatic.model.attraction4_hartree != 0)
                or np.any(self.electrostatic.model.attraction6_hartree != 0)):
            raise ValueError('radial attraction must be included exactly once')
        if self.electrostatic.model.radial_form=='exp-gaussian-powers' and np.any(self.electrostatic.model.attraction8_hartree!=0):
            raise ValueError('radial attraction must be included exactly once')
        if terms==4:
            self.reference_angstrom=references.copy()
            record=self.electrostatic.model.to_dict()
            record.pop('beta',None)
            unique=[];unique_references=[];indices=[]
            for pair,reference in zip(self.pivots,references):
                key=tuple(sorted(map(int,pair)))
                if key not in unique:unique.append(key);unique_references.append(float(reference))
                index=unique.index(key)
                if abs(unique_references[index]-reference)>1e-12:
                    raise ValueError('one qualified vdW reference per physical pivot pair required')
                indices.append(index)
            self._curve_pair_indices=np.array(indices,int);count=len(unique)
            record.update(exppe_pairs=[[a,b,i] for i,(a,b) in enumerate(unique)],
                epsilon_hartree=[0.]*count,r_min_angstrom=unique_references,
                alpha=(self.exponent_per_angstrom*np.array(unique_references)).tolist(),radial_form=self.radial_form,
                attraction4_hartree=[0.]*count,attraction6_hartree=[0.]*count,attraction8_hartree=[0.]*count,
                gaussian_attraction_beta_per_angstrom=self.gaussian_beta_per_angstrom,
                repulsion_reference_scale=self.repulsion_reference_scale)
            from matrix_engines.exppe_gaussian import ExpPEGaussianModel
            self._radial_basis=MappedExpPEGaussianModel(self.electrostatic.atoms,self.electrostatic.recipes,ExpPEGaussianModel.from_dict(record))
        self.partition = LocalHermiteSurface((), self.centers, self.widths, 'gaussian')

    def design_jets(self, geometries, frames=None, *, gradient=True):
        """Linear value/force features, including both partition derivatives."""
        if self.radial_form=='exp-gaussian-powers':
            return self._gaussian_design_jets(geometries,frames,gradient=gradient)
        xyz = np.ascontiguousarray(geometries, dtype=float)
        n, atoms, _ = xyz.shape; size = self.coefficients.size
        design = np.zeros((n, 1+3*atoms if gradient else 1, size))
        projection_stop = 1+sum(map(len, self.chart.fragment_atoms))
        for permutation in self.atom_permutations:
            image = np.ascontiguousarray(xyz[:, permutation])
            if gradient:
                q, jac = self.chart.jets(image)
            else:
                q = self.chart.features(image); jac = np.empty((n, 0, q.shape[1]))
            angular, da = gram_orientation_points(q, jac, np.ones(q.shape[1]),
                projection_stop, self.radial_extent)
            weights, dw = self.partition.partition(angular, da)
            for j, (a, b) in enumerate(self.pivots):
                delta = image[:, a]-image[:, b]; radius = np.linalg.norm(delta, axis=1)
                values, slopes = exp46_features(radius, self.exponent_per_angstrom, self.reference_angstrom)
                columns = slice(3*j, 3*j+3)
                design[:, 0, columns] += weights[:, j, None]*values
                if gradient:
                    local = dw[:, j, :, None]*values[:, None, :]
                    radial = weights[:, j, None, None]*slopes[:, None, :]*(
                        BOHR_ANGSTROM*delta/radius[:, None])[:, :, None]
                    local[:, 3*a:3*a+3] += radial
                    local[:, 3*b:3*b+3] -= radial
                    inverse = np.argsort(permutation)
                    design[:, 1:, columns] += local.reshape(n, atoms, 3, 3)[:, inverse].reshape(n, 3*atoms, 3)
        design /= len(self.atom_permutations)
        if frames is not None:
            return np.concatenate((design[:, :1],
                np.einsum('nka,nap->nkp', np.asarray(frames, float), design[:, 1:])), axis=1)
        return design

    def _gaussian_design_jets(self,geometries,frames=None,*,gradient=True):
        from .capture_radial_linear import pair_radial_design
        from matrix_engines.virtual_sites import mapped_sites
        xyz=np.ascontiguousarray(geometries,dtype=float);n,atoms,_=xyz.shape
        count=len(self.centers);rows=1+3*atoms if gradient else 1
        design=np.zeros((n,rows,count,4));stop=1+sum(map(len,self.chart.fragment_atoms))
        for permutation in self.atom_permutations:
            image=np.ascontiguousarray(xyz[:,permutation])
            aug=mapped_sites(image,self.electrostatic.recipes)
            site_weights=self.electrostatic.model.radial_site_weights
            radial_centers=aug if site_weights is None else site_weights[None]@aug
            radius=np.linalg.norm(radial_centers[:,self.pivots[:,0]]-radial_centers[:,self.pivots[:,1]],axis=2)
            if np.any(radius<=0):raise ValueError('distinct radial pivot sites required')
            if gradient:
                q,jac=self.chart.jets(image)
                physical=pair_radial_design(self._radial_basis,image,
                    np.broadcast_to(np.eye(3*atoms),(n,3*atoms,3*atoms)),self.exponent_per_angstrom,
                    self._radial_basis.model.r_min_angstrom,form=self.radial_form,beta=self.gaussian_beta_per_angstrom,
                    repulsion_scale=self.repulsion_reference_scale).reshape(n,rows,-1,4)[:,:,self._curve_pair_indices]
            else:
                q=self.chart.features(image);jac=np.empty((n,0,q.shape[1]))
                value,_=gaussian_power_exp_features(radius,self.exponent_per_angstrom,
                    self.reference_angstrom[None],self.gaussian_beta_per_angstrom,self.repulsion_reference_scale)
                physical=value[:,None]
            angular,da=gram_orientation_points(q,jac,np.ones(q.shape[1]),stop,self.radial_extent)
            w,dw=self.partition.partition(angular,da)
            design[:,0]+=w[:,:,None]*physical[:,0]
            if gradient:
                local=w[:,None,:,None]*physical[:,1:]+dw.transpose(0,2,1)[:,:,:,None]*physical[:,:1]
                inverse=np.argsort(permutation)
                design[:,1:]+=local.reshape(n,atoms,3,count,4)[:,inverse].reshape(n,3*atoms,count,4)
        design=design.reshape(n,rows,count*4)/len(self.atom_permutations)
        if frames is not None:
            return np.concatenate((design[:,:1],np.einsum('nka,nap->nkp',np.asarray(frames,float),design[:,1:])),axis=1)
        return design

    def __call__(self, geometries):
        x = np.asarray(geometries, float)
        return self.electrostatic(x)+self.design_jets(x, gradient=False)[:, 0]@self.coefficients.ravel()

    def cartesian_energy_gradient(self, xyz):
        x = np.asarray(xyz, float)
        e, g = self.electrostatic.cartesian_energy_gradient(x)
        jet = self.design_jets(x[None])[0]@self.coefficients.ravel()
        return float(e+jet[0]), g+jet[1:].reshape(x.shape)

    def predict_jets(self, xyz, frames):
        x = np.asarray(xyz, float); f = np.asarray(frames, float)
        e, g, _, _ = self.electrostatic.evaluate_arrays(x)
        mean = np.column_stack((e, np.einsum('nka,na->nk', f, g.reshape(len(x), -1))))
        return mean+np.einsum('nkp,p->nk', self.design_jets(x, f), self.coefficients.ravel())

    def to_dict(self):
        record=dict(schema='matrix.bane.local_analytic_radial.v1',
            electrostatic=self.electrostatic.to_dict(), fragment_atoms=[list(g) for g in self.chart.fragment_atoms],
            centers=self.centers.tolist(), widths=self.widths.tolist(), pivots=self.pivots.tolist(),
            exponent_per_angstrom=self.exponent_per_angstrom, coefficients=self.coefficients.tolist(),
            atom_permutations=[list(p) for p in self.atom_permutations], radial_extent=self.radial_extent,
            reference_angstrom=self.reference_angstrom.tolist() if isinstance(self.reference_angstrom,np.ndarray) else self.reference_angstrom)
        if self.radial_form!='exp-4-6':record.update(radial_form=self.radial_form,
            gaussian_beta_per_angstrom=self.gaussian_beta_per_angstrom,repulsion_reference_scale=self.repulsion_reference_scale)
        return record

    @classmethod
    def from_dict(cls, record):
        if record.get('schema') != 'matrix.bane.local_analytic_radial.v1':
            raise ValueError('unsupported local analytic radial field')
        return cls(MappedExpPEGaussianModel.from_dict(record['electrostatic']),
            FragmentAngularGramChart(tuple(tuple(g) for g in record['fragment_atoms'])),
            np.asarray(record['centers']), np.asarray(record['widths']), np.asarray(record['pivots']),
            record['exponent_per_angstrom'], np.asarray(record['coefficients']),
            tuple(tuple(p) for p in record['atom_permutations']), record['radial_extent'], record['reference_angstrom'],record.get('radial_form','exp-4-6'),
            record.get('gaussian_beta_per_angstrom',.5),record.get('repulsion_reference_scale',1.))

    @property
    def potential_id(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, allow_nan=False).encode()).hexdigest()


def fit_local_radial_coefficients(field, xyz, frames, observations, *, source_roles,observation_weights=None):
    """The native column-scaled positive-amplitude solve, zero-centered ridge."""
    x, f, y = map(lambda a: np.asarray(a, float), (xyz, frames, observations))
    if len(source_roles) != len(x) or any(r != 'qm_training' for r in source_roles):
        raise ValueError('only construction labels may enter the coefficient solve')
    e, g, _, _ = field.electrostatic.evaluate_arrays(x)
    target = y-np.column_stack((e, np.einsum('nka,na->nk', f, g.reshape(len(x), -1))))
    design = field.design_jets(x, f); dimension = design.shape[-1]
    matrix = design.reshape(-1, dimension)/1e-4/np.sqrt(len(x))
    rhs = target.ravel()/1e-4/np.sqrt(len(x))
    if observation_weights is not None:
        weights=np.broadcast_to(np.asarray(observation_weights,float),y.shape)
        if not np.isfinite(weights).all() or np.any(weights<0) or not np.any(weights>0):
            raise ValueError('finite nonnegative observation weights required')
        root=np.sqrt(weights.ravel());matrix=matrix*root[:,None];rhs=rhs*root
    scale = np.maximum(np.linalg.norm(matrix, axis=0), 1e-30)
    normalized = np.vstack((matrix/scale, .01*np.eye(dimension)))
    result = lsq_linear(normalized, np.r_[rhs, np.zeros(dimension)],
                        bounds=(0, np.inf), tol=1e-13, max_iter=1000)
    report = dict(converged=bool(result.success), status=int(result.status), message=result.message,
        iterations=int(result.nit), optimality=float(result.optimality), cost=float(2*result.cost),
        parameter_count=dimension, regularization=1e-4, tolerance=1e-13, max_iterations=1000,
        solver='scipy.optimize.lsq_linear', controls_used=False)
    field.coefficients = (result.x/scale).reshape(field.coefficients.shape)
    error = np.einsum('nkp,p->nk', design, field.coefficients.ravel())-target
    report.update(training_energy_max=float(abs(error[:, 0]).max()),
                  training_gradient_max=float(abs(error[:, 1:]).max()))
    return field, report


@dataclass
class SignedLocalRadialCorrection:
    """Complete common field plus a signed local correction, counted once."""
    common: object
    basis: LocalAnalyticRadialInteraction
    coefficients: np.ndarray

    def __post_init__(self):
        self.coefficients = np.asarray(self.coefficients, float)
        if self.coefficients.shape != self.basis.coefficients.shape or not np.isfinite(self.coefficients).all():
            raise ValueError('finite signed residual coefficients matching the frozen basis required')
        if np.any(self.basis.coefficients != 0):
            raise ValueError('the design owner must contain no fitted radial amplitude')

    @property
    def chart(self):
        return self.basis.chart

    def common_values(self, geometries):
        x = np.asarray(geometries, float)
        return .5*(self.common(x)+self.common(-x))

    def common_jets(self, geometries, frames):
        x = np.ascontiguousarray(geometries, dtype=float); f = np.asarray(frames, float)
        def evaluate(points, directions):
            if hasattr(self.common, 'predict_jets'):
                return self.common.predict_jets(points, directions)
            e, g, _, _ = self.common.evaluate_arrays(points)
            return np.column_stack((e, np.einsum('nka,na->nk', directions, g.reshape(len(points), -1))))
        return .5*(evaluate(x, f)+evaluate(-x, -f))

    def __call__(self, geometries):
        x = np.asarray(geometries, float)
        return self.common_values(x)+self.basis.design_jets(x, gradient=False)[:, 0]@self.coefficients.ravel()

    def cartesian_energy_gradient(self, xyz):
        x = np.asarray(xyz, float)
        e, g = self.common.cartesian_energy_gradient(x)
        en, gn = self.common.cartesian_energy_gradient(-x)
        delta = self.basis.design_jets(x[None])[0]@self.coefficients.ravel()
        return float(.5*(e+en)+delta[0]), .5*(g-gn)+delta[1:].reshape(x.shape)

    def predict_jets(self, xyz, frames):
        return self.common_jets(xyz, frames)+np.einsum('nkp,p->nk',
            self.basis.design_jets(xyz, frames), self.coefficients.ravel())

    def to_dict(self):
        return dict(schema='matrix.bane.signed_local_radial_correction.v1', common=self.common.to_dict(),
            basis=self.basis.to_dict(), coefficients=self.coefficients.tolist(),
            common_projection='identity-and-global-inversion', common_counted_once=True)

    @classmethod
    def from_dict(cls, record):
        if (record.get('schema') != 'matrix.bane.signed_local_radial_correction.v1'
                or record.get('common_projection') != 'identity-and-global-inversion'
                or record.get('common_counted_once') is not True):
            raise ValueError('unsupported signed local radial composition')
        from .capture_scan_patch import ScanCompletedPairInteraction
        from .capture_pair_field import PairResidualInteraction
        from .capture_shared_radial import SharedRadialInteraction
        constructors = {'matrix.bane.scan_completed_pair.v1': ScanCompletedPairInteraction,
                        'matrix.bane.pair_residual.v1': PairResidualInteraction,
                        'matrix.bane.shared_radial.v1': SharedRadialInteraction,
                        'matrix.engines.mapped_exppe_gaussian.v1': MappedExpPEGaussianModel}
        parent = record['common']; kind = parent.get('schema')
        if kind not in constructors:
            raise ValueError('unsupported frozen common field')
        return cls(constructors[kind].from_dict(parent),
                   LocalAnalyticRadialInteraction.from_dict(record['basis']), np.asarray(record['coefficients']))

    @property
    def potential_id(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, allow_nan=False).encode()).hexdigest()
