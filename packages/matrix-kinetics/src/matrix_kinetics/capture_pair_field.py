"""One independent conservative interaction: physical pair field plus QM residual."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import numpy as np

from matrix_engines.exppe_gaussian import ExpPEGaussianModel
from .capture_pes import EnvelopedHermiteResidual, RigidNuclearChart, RigidPoseChart, PairDistanceChart, FragmentAngularGramChart, FragmentBodyChart


@dataclass
class PairResidualInteraction:
    pair: ExpPEGaussianModel
    chart: RigidPoseChart | PairDistanceChart
    residual: EnvelopedHermiteResidual
    project_pair_inversion: bool = False

    def __post_init__(self):
        expected = (-4 if type(self.chart) is FragmentAngularGramChart else
                    self.chart.effective_power if type(self.chart) is PairDistanceChart else 1)
        if self.residual.envelope_feature_power != expected:
            raise ValueError('feature chart and physical-distance envelope must agree')

    def __call__(self, geometries_angstrom):
        xyz = np.asarray(geometries_angstrom, float)
        energy = self.pair(xyz)
        if self.project_pair_inversion:
            energy = .5*(energy+self.pair(-xyz))
        return energy+self.residual.energy_values(self.chart.features(xyz))

    def cartesian_energy_gradient(self, coordinates_angstrom):
        xyz = np.asarray(coordinates_angstrom, float)
        e, g = self.pair.cartesian_energy_gradient(xyz)
        if self.project_pair_inversion:
            inverted_e, inverted_g = self.pair.cartesian_energy_gradient(-xyz)
            e, g = .5*(e+inverted_e), .5*(g-inverted_g)
        q, jac = self.chart.jets(xyz[None])
        delta, feature_gradient = self.residual.predict(q)
        return float(e+delta[0]), g+(jac[0]@feature_gradient[0]).reshape(xyz.shape)

    def predict_jets(self, geometries_angstrom, frames):
        xyz = np.asarray(geometries_angstrom, float)
        frames = np.asarray(frames, float)
        count = len(xyz)
        if self.project_pair_inversion:
            pair_xyz = np.concatenate((xyz, -xyz))
            pair_frames = np.concatenate((frames, -frames))
        else:
            pair_xyz, pair_frames = xyz, frames
        if hasattr(self.pair, 'predict_jets'):
            mean = self.pair.predict_jets(pair_xyz, pair_frames)
        else:
            e, g, _, _ = self.pair.evaluate_arrays(pair_xyz)
            mean = np.column_stack((e, np.einsum('nka,na->nk', pair_frames, g.reshape(len(pair_xyz), -1))))
        if self.project_pair_inversion:
            mean = .5*(mean[:count]+mean[count:])
        q, jac = self.chart.jets(xyz)
        dq = np.einsum('nka,nap->nkp', frames, jac)
        de, dg = self.residual.predict(q, dq)
        return mean+np.column_stack((de,dg))

    def to_dict(self):
        if type(self.chart) is FragmentBodyChart:
            chart=dict(kind='fragment-body',fragment_atoms=[list(map(int,g)) for g in self.chart.fragment_atoms],
                       frame_atoms=list(map(int,self.chart.frame_atoms)))
        elif type(self.chart) is FragmentAngularGramChart:
            chart=dict(kind='fragment-angular-gram',fragment_atoms=[list(g) for g in self.chart.fragment_atoms])
        elif type(self.chart) is PairDistanceChart:
            chart = dict(kind='pair-distances', pairs=[list(p) for p in self.chart.pairs])
            if self.chart.power!=1:chart['power']=self.chart.power
            if self.chart.inverse:
                if self.residual.envelope_feature_power != -1:
                    raise ValueError('inverse chart requires a physical-distance decaying envelope')
                chart['inverse'] = True
        else:
            chart = dict(frame_atoms=list(self.chart.frame_atoms), partner_atoms=list(self.chart.partner_atoms))
        if type(self.chart) is RigidPoseChart:
            chart['kind'] = 'position-axis'
        elif type(self.chart) not in (RigidNuclearChart, PairDistanceChart, FragmentAngularGramChart, FragmentBodyChart):
            raise ValueError('unsupported independent interaction chart')
        record = dict(schema='matrix.bane.pair_residual.v1', pair=self.pair.to_dict(),
                      chart=chart, residual=self.residual.to_dict())
        if self.project_pair_inversion:
            record['project_pair_inversion'] = True
        return record

    @classmethod
    def from_dict(cls, record):
        if record.get('schema') != 'matrix.bane.pair_residual.v1': raise ValueError('unsupported independent interaction')
        kind = record['chart'].get('kind', 'two-nucleus')
        charts = {'two-nucleus': RigidNuclearChart, 'position-axis': RigidPoseChart}
        if kind == 'fragment-body':
            chart=FragmentBodyChart(tuple(tuple(g) for g in record['chart']['fragment_atoms']),
                                    tuple(record['chart']['frame_atoms']))
        elif kind == 'fragment-angular-gram':
            chart=FragmentAngularGramChart(tuple(tuple(g) for g in record['chart']['fragment_atoms']))
        elif kind == 'pair-distances':
            chart = PairDistanceChart(tuple(tuple(p) for p in record['chart']['pairs']),
                                      inverse=record['chart'].get('inverse',False),power=record['chart'].get('power',1))
        elif kind in charts:
            chart = charts[kind](tuple(record['chart']['frame_atoms']), tuple(record['chart']['partner_atoms']))
        else:
            raise ValueError('unsupported independent interaction chart')
        pair_record = record['pair']
        if pair_record.get('schema') == 'matrix.engines.mapped_exppe_gaussian.v1':
            from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
            pair = MappedExpPEGaussianModel.from_dict(pair_record)
        elif pair_record.get('schema') == 'matrix.bane.scan_completed_pair.v1':
            from .capture_scan_patch import ScanCompletedPairInteraction
            pair = ScanCompletedPairInteraction.from_dict(pair_record)
        elif pair_record.get('schema') == 'matrix.bane.shared_radial.v1':
            from .capture_shared_radial import SharedRadialInteraction
            pair = SharedRadialInteraction.from_dict(pair_record)
        elif pair_record.get('schema') == 'matrix.bane.contact_window.v1':
            from .capture_contact_window import ContactWindowInteraction
            pair = ContactWindowInteraction.from_dict(pair_record)
        elif pair_record.get('schema') == 'matrix.bane.local_analytic_radial.v1':
            from .capture_local_radial import LocalAnalyticRadialInteraction
            pair = LocalAnalyticRadialInteraction.from_dict(pair_record)
        elif pair_record.get('schema') == 'matrix.bane.signed_local_radial_correction.v1':
            from .capture_local_radial import SignedLocalRadialCorrection
            pair = SignedLocalRadialCorrection.from_dict(pair_record)
        else:
            pair = ExpPEGaussianModel.from_dict(pair_record)
        residual_record=record['residual']
        if residual_record.get('schema')=='matrix.bane.morse_pip_residual.v1':
            from .morse_pip import MorsePIPResidual
            residual=MorsePIPResidual.from_dict(residual_record)
        elif residual_record.get('schema') in ('matrix.bane.symmetric_nn_residual.v1','matrix.bane.symmetric_nn_residual.v2'):
            from .capture_nn import SymmetricEnvelopedNetwork
            residual=SymmetricEnvelopedNetwork.from_dict(residual_record)
        elif residual_record.get('schema')=='matrix.bane.global_radial_angular_residual.v1':
            from .capture_global_radial import GlobalRadialAngularResidual
            residual=GlobalRadialAngularResidual.from_dict(residual_record)
        elif residual_record.get('schema')=='matrix.bane.shepard_capture_residual.v1':
            from .capture_shepard import ShepardCaptureResidual
            residual=ShepardCaptureResidual.from_dict(residual_record)
        elif residual_record.get('schema')=='matrix.bane.orientation_hermite_residual.v1':
            from .capture_local_orientation import OrientationHermiteResidual
            residual=OrientationHermiteResidual.from_dict(residual_record)
        else:
            residual=EnvelopedHermiteResidual.from_dict(residual_record)
        return cls(pair, chart, residual, project_pair_inversion=record.get('project_pair_inversion', False))

    @property
    def potential_id(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, allow_nan=False).encode()).hexdigest()
