"""Same acquired PES/DMS in the exact bond-fixed kinetic chart.

Only value-level proper rotations are used away from the reference. This is
not a differentiated Eckart jet and never differentiates SVD singular vectors.
"""
import numpy as np
from fluoroethylene_field import ResidentFluoroethyleneField, BOHR
from matrix_trinity.polyspherical_kinetic import BondFixedKinetic


class NativeFluoroethyleneField:
    def __init__(self, campaign, label='curvilinear_fit_derivative_only'):
        self.source = ResidentFluoroethyleneField(campaign, label, 'curvilinear')
        old = self.source.geometry
        if self.source.polynomial_chart != 'curvilinear':
            raise ValueError('The same qualified curvilinear polynomial field is required')
        self.kinetic = BondFixedKinetic(((0, 1), (0, 3), (0, 4), (1, 2), (1, 5)), old.masses)
        self.native_reference = old.internal.copy()
        self.native_reference[:5] *= BOHR
        self.native_reference[7:9] = np.pi-self.native_reference[7:9]
        self.native_reference[9:] = (np.pi, 0., np.pi)
        C = np.eye(12)
        C[7, 7] = C[8, 8] = -1
        C[11, 10] = -1
        self.normal_map = np.linalg.solve(old.normal_chart, C)
        self.log_reference = self.log_coordinates(self.native_reference)

    @staticmethod
    def log_coordinates(native):
        s = np.asarray(native, float)
        return np.concatenate((np.log(s[..., :5]), np.log(np.tan(s[..., 5:9]/2)),
                               s[..., 9:]), axis=-1)

    def normal_coordinates(self, native):
        return (self.log_coordinates(native)-self.log_reference)@self.normal_map.T

    def values(self, native):
        """Return potential, native-frame dipole and native-to-Eckart rotation."""
        native = np.atleast_2d(native)
        q = self.normal_coordinates(native)
        potential = self.source.potential(q)
        dipole_eckart = self.source.dipole(q)
        xyz, _ = self.kinetic.geometry(native)
        old = self.source.geometry
        cov = np.einsum('a,pai,aj->pij', old.masses, xyz, old.origin*BOHR)
        u, _, vt = np.linalg.svd(cov)
        u[:, :, -1] *= np.linalg.det(u@vt)[:, None]
        rotation = u@vt
        dipole_native = np.einsum('pji,pi->pj', rotation, dipole_eckart)
        return potential, dipole_native, rotation

    def normal_flat_field(self, points, *, frame='eckart'):
        """Unexpanded native operator on the source normal-coordinate tangent.

        The density connection is expressed as its exact scalar instead of
        covariant weak derivatives. Both descriptions represent the same H.
        An Eckart-frame option reuses the qualified original geometry owner;
        the full body-frame DMS and rotational metric are transported together.
        """
        from matrix_dvr.full_metric import KINETIC_CM_AMU_ANGSTROM2
        from matrix_trinity.polyspherical_kinetic import LogNormalKinetic
        from matrix_trinity.full_metric_weak_form import RovibPointField
        if not hasattr(self,'_normal_flat_kinetic'):
            self._normal_flat_kinetic=LogNormalKinetic(self.kinetic,self.log_reference,
                self.normal_map,kinetic_conversion=KINETIC_CM_AMU_ANGSTROM2)
        metric,scalar,native=self._normal_flat_kinetic.values(points)
        if frame=='eckart':
            _,g,_=self.source.geometry.curvilinear(np.atleast_2d(points))
            # The vibrational block and scalar are frame invariant. Retain
            # the independently qualified Eckart metric as one complete object.
            error=np.max(abs(g['kinetic_cm'][:,:12,:12]-metric[:,:12,:12]))
            if error>1e-6:
                raise ValueError('Native/Eckart vibrational metric covariance failed')
            metric=g['kinetic_cm']
            potential=self.source.potential(np.atleast_2d(points))
            dipole=self.source.dipole(np.atleast_2d(points))
        elif frame=='native':
            potential,dipole,_=self.values(native)
        else:
            raise ValueError('native or eckart rotational frame required')
        return RovibPointField(metric,np.zeros((len(native),self.kinetic.dimension)),
            potential+scalar,dipole,'CH2CHF:source-curvilinear-normal:'+frame+':flat',
            'same exact SOP and acquired PES/DMS; density connection represented once by its scalar')
