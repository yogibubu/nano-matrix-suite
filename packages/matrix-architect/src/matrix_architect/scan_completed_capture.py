"""Conservative reconstruction of retained radial scans on a frozen field.

The electronic radial/angular jets and the frozen parent's restricted jets
use the same supplied contact chart. Their scalar difference is blended with
compact C4 windows. Dense parent restrictions contain fitted-field values,
never additional electronic observations.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .capture_batch import contact_pose_descriptors, capture_descriptors, inner_residual_window, _positive_flat_window
from .component_capture import ComponentCaptureInteraction
from .contact_scan import ContactScanResponse
from .positive_completion import ProtectedGapCompletion, ForceCompatibleLowerEnvelope


class ScanCompletedCaptureInteraction:
    def __init__(self, record):
        if record.get('schema') != 'matrix.architect.scan_completed_capture.v1':
            raise ValueError('unsupported radial-scan completion')
        self.record = json.loads(json.dumps(record))
        self.parent = ComponentCaptureInteraction(record['parent'])
        identity = self.parent.implementation_id+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.implementation_id = hashlib.sha256(identity.encode()).hexdigest()
        self.parameter_id = hashlib.sha256(json.dumps(self.record, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        self.potential_id = hashlib.sha256((self.parameter_id+self.implementation_id).encode()).hexdigest()
        self.patches = []
        for patch in self.record['radial_scans']:
            response = ContactScanResponse.from_dict(patch['electronic_response'])
            restricted = ContactScanResponse.from_dict(patch['parent_restriction'])
            center, projection = np.asarray(patch['angular_center']), np.asarray(patch['projection'])
            if (center.shape != (5,) or projection.shape != (5,4)
                    or not np.all(np.isfinite(projection))
                    or not np.allclose(projection.T@projection, np.eye(4), atol=1e-10)
                    or patch['angular_support_radius'] <= 0
                    or response.interval != restricted.interval):
                raise ValueError('matching supplied scan chart and finite compact support required')
            self.patches.append((patch, response, restricted, center, projection))
        self.completion = None
        if self.record.get('positive_shape_completion'):
            spec=self.record['positive_shape_completion']
            self.completion=ProtectedGapCompletion.from_dict(spec['field'])
            self.prior=ForceCompatibleLowerEnvelope.from_dict(self.record['shape_reference'])

    def _coordinates(self, x):
        return self.parent._coordinates(x)

    def __call__(self, geometries_angstrom):
        x = np.asarray(geometries_angstrom, float)
        energy = self.parent(x)
        for patch, electronic, restricted, center, projection in self.patches:
            a,b=patch['contact_atoms']
            radius=np.linalg.norm(x[:,a]-x[:,b],axis=1)
            low,high=electronic.interval
            active=(radius>low)&(radius<high)
            if not active.any():
                continue
            ids=np.flatnonzero(active);xx=x[ids];rr=radius[ids]
            geometry_record=dict(self.record,attachment_pairs=[patch['contact_atoms']])
            pose=contact_pose_descriptors(xx,geometry_record)[:,:5]
            delta=pose-center
            angular=_positive_flat_window(np.sum(delta*delta,axis=1)/patch['angular_support_radius']**2)
            width=patch['radial_transition_width_angstrom']
            radial=(1-inner_residual_window(rr,low,low+width))*inner_residual_window(rr,high-width,high)
            q=delta@projection
            energy[ids]+=radial*angular*(electronic.energy_values(rr,q)-restricted.energy_values(rr,q))
        if self.completion is not None:
            spec=self.record['positive_shape_completion'];q=self._coordinates(x)
            lower=self.prior.values(capture_descriptors(x,self.record)[0])
            width=spec['deficit_width_hartree']
            amplitude=(1+(q[:,:3]**2).sum(-1)/9)**-spec['envelope_power']
            energy+=self.completion.energy_values(q,amplitude)*width*np.logaddexp(0.,(lower-energy)/width)
        return energy
