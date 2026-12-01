"""Resident evaluation of conservative pose corrections on a frozen field."""
import hashlib
import json
from pathlib import Path
from itertools import combinations_with_replacement

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from .capture_batch import FrozenCaptureInteraction, capture_descriptors, inner_residual_window
from .positive_completion import ForceCompatibleLowerEnvelope, ProtectedGapCompletion
from .partitioned_residual import PartitionedResidualFit


def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)

def rigid_pose(xyz, atoms):
    # Frame from the C-O bond and hydroxyl H. The coordinates do not depend
    # on translation, rotation, or the numbering of the three methyl H atoms.
    a=unit(xyz[:,atoms[1]]-xyz[:,atoms[0]])
    v=xyz[:,atoms[2]]-xyz[:,atoms[1]]
    b=unit(v-np.sum(a*v,axis=1,keepdims=True)*a)
    c=np.cross(a,b)
    basis=np.stack((a,b,c),axis=1)
    o=np.einsum('nij,nj->ni',basis,xyz[:,atoms[3]]-xyz[:,atoms[1]])
    h=np.einsum('nij,nj->ni',basis,unit(xyz[:,atoms[4]]-xyz[:,atoms[3]]))
    return np.c_[o,h]

def chart(xyz,patch):
    pose=rigid_pose(xyz, patch['frame_atoms'])
    q=np.c_[pose[:,:3]-patch['origin'],pose[:,3:]@patch['orientation']]
    return (q@patch['basis']-patch['midpoint'])/patch['scale']

def hermite_value(q,patch):
    s=q[:,0]; t=q[:,1:]
    return np.polynomial.polynomial.polyval(s,patch['bend_coefficients'])+np.sum(
        t*(patch['transverse_coefficients'][0]+s[:,None]*patch['transverse_coefficients'][1]),axis=1)

def tangent_factor(q,patch):
    s=q[:,0]; t=q[:,1:]
    t2=np.sum(t*t,axis=1)
    # Unit suppression away from the sampled line. Values and first
    # derivatives of this correction vanish on the two bend endpoints.
    return ((1-s*s)**2/(1+(1-s*s)**2))*(t2/(1+t2))

def local_response(q,patch):
    if 'bend_line' in patch:
        return bend_line_response(q, patch) + bend_cross_basis(q, patch['bend_cross_order']) @ patch['bend_cross_fit']
    if 'local_polynomial_fit' in patch:
        return controlled_basis(q,patch['local_polynomial_order'], protect=False) @ patch['local_polynomial_fit']
    response=hermite_value(q,patch)+tangent_factor(q,patch)*(
        patch['third_correction'][0]+(q-patch['third_point'])@patch['third_correction'][1:])
    if 'transverse_fit' in patch:
        response+=controlled_basis(q,patch['transverse_order'])@patch['transverse_fit']
    return response

def controlled_basis(q,order,*,protect=True):
    s=q[:,0]
    factor=(1-s*s)**2/(1+(1-s*s)**2)
    columns=[np.ones(len(q))]
    for degree in range(1,order+1):
        for powers in combinations_with_replacement(range(5),degree):
            if degree == 4 and powers.count(0) < 2:
                continue
            columns.append(np.prod(q[:,powers],axis=1))
    basis = np.column_stack(columns)
    return factor[:,None]*basis if protect else basis

def bend_line_response(q, patch):
    s = q[:,0]
    radial, slope = patch['splines']
    return radial(s) + np.einsum('ni,ni->n', q[:,1:], slope(s))

def bend_cross_basis(q, order):
    s, t = q[:,0], q[:,1:]
    transverse = np.column_stack([t[:,i]*t[:,j]
                      for i,j in combinations_with_replacement(range(4),2)])
    if order == 1:
        return np.column_stack((transverse,s[:,None]*transverse))
    if order == 2:
        cubic = np.column_stack([np.prod(t[:,terms],axis=1)
                                for terms in combinations_with_replacement(range(4),3)])
        return np.column_stack((transverse,s[:,None]*transverse,cubic))
    return transverse


class RepulsiveEndContinuation:
    """Continue the endpoint energy and first two radial derivatives."""
    def __init__(self, response, alpha):
        self.original = response
        self.alpha = alpha
        self.interval = (0., response.interval[1])

    def energy_values(self, r, q):
        edge = self.original.interval[0]
        low = r < edge
        result = self.original.energy_values(np.maximum(r, edge), q)
        if np.any(low):
            _, g, h = self.original.jets(np.full(low.sum(), edge), q[low])
            x = edge-r[low]
            a = self.alpha
            scale = np.maximum(abs(g[:,0])/a, abs(h[:,0,0])/a**2)
            ax = a*x
            result[low] += -g[:,0]*x+.5*h[:,0,0]*x**2+scale*(np.expm1(ax)-ax-.5*ax**2)
        return result


def switch(t):
    t = np.clip(t, 0., 1.)
    return t**3*(10+t*(-15+6*t))


class FrozenPoseCaptureInteraction:
    """Evaluate frozen pose terms, followed by compact scalar jet corrections."""
    def __init__(self, payload):
        if payload.get('schema') != 'matrix.architect.frozen_pose_capture.v1':
            raise ValueError('unsupported frozen pose interaction')
        self.native = FrozenCaptureInteraction(payload['parent'])
        self.record = self.native.record
        if 'contact_shell_reference' in payload:
            self.native.contact_shell_parent = FrozenCaptureInteraction(payload['contact_shell_reference'])
        self.axis_atoms = tuple(payload['frame_atoms'])
        self.mapped_atoms = tuple(payload['permuted_atoms'])
        self.left, self.right = (tuple(v) for v in payload['distance_fragments'])
        self.contacts = tuple(payload['weight_contact_atoms'])
        self.contact_partner = payload['weight_contact_partner']
        alpha = float(payload['end_continuation_inverse_angstrom'])
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('positive endpoint continuation exponent required')
        self.native.contact_scans = [(a,RepulsiveEndContinuation(b,alpha))
                                     for a,b in self.native.contact_scans]
        self.corrections = []
        for v in payload['residuals']:
            self.corrections.append((v,PartitionedResidualFit.from_dict(v['field'])))
        self.patches = []
        for row in payload['pose_patches']:
            p = {k:np.array(v) if isinstance(v,list) else v for k,v in row.items()}
            p['frame_atoms'] = self.axis_atoms
            if 'bend_line' in p:
                p['splines'] = (CubicHermiteSpline(p['bend_knots'],p['bend_energy'],p['bend_gradient']),
                                CubicSpline(p['bend_knots'],p['bend_transverse_gradient'],axis=0))
            self.patches.append(p)
        correction = payload['retained_correction']
        self.centers,self.radii,self.offset,self.slopes = (
            np.asarray(correction[key],float) for key in ('centers','radii_angstrom',
                                                        'offset_hartree','slopes_hartree_per_angstrom'))
        if (self.centers.shape != self.slopes.shape or self.centers.ndim != 2
                or self.radii.shape != self.offset.shape or self.radii.shape != (len(self.centers),)
                or not all(np.all(np.isfinite(v)) for v in (self.centers,self.radii,self.offset,self.slopes))
                or np.any(self.radii<=0)):
            raise ValueError('invalid retained correction parameters')
        spec = payload.get('protected_shape_completion')
        self.shape_completion = None
        if spec:
            self.shape_completion = ProtectedGapCompletion.from_dict(spec['field'])
            self.shape_lower = ForceCompatibleLowerEnvelope.from_dict(self.record['shape_reference'])
            self.shape_interval = spec['radial_interval_angstrom']
            self.shape_width = float(spec['deficit_width_hartree'])
            if not np.isfinite(self.shape_width) or self.shape_width<=0:
                raise ValueError('positive shape deficit width required')
        self.implementation_id = hashlib.sha256(self.native.implementation_id.encode()
                                                + Path(__file__).read_bytes()).hexdigest()
        parameter_bytes = json.dumps(payload,sort_keys=True,separators=(',',':')).encode()
        self.potential_id = hashlib.sha256(self.implementation_id.encode()+parameter_bytes).hexdigest()

    def canonicalize(self, x):
        a,c,p,_,_ = self.axis_atoms
        axis = unit(x[:,a]-x[:,c])
        plane = x[:,p]-x[:,a]
        plane = unit(plane-np.sum(axis*plane,axis=1)[:,None]*axis)
        normal = np.cross(axis,plane)
        vectors = x[:,self.mapped_atoms]-x[:,c,None]
        angle = np.arctan2(np.einsum('nki,ni->nk',vectors,normal),
                           np.einsum('nki,ni->nk',vectors,plane))
        order = np.argsort(np.mod(angle+5*np.pi/6,2*np.pi),axis=1)[:,::-1]
        canonical = x.copy()
        canonical[:,self.mapped_atoms] = np.take_along_axis(x[:,self.mapped_atoms],order[:,:,None],axis=1)
        return canonical

    def descriptors(self, canonical):
        distances = np.linalg.norm(canonical[:,self.left,None]-canonical[:,None,self.right],axis=-1)
        radius = distances.mean(axis=(-2,-1))
        z = np.column_stack((radius,(distances-radius[:,None,None]).reshape(len(canonical),-1)))
        contacts = np.linalg.norm(canonical[:,self.contacts]-canonical[:,self.contact_partner,None],axis=-1)
        return z,radius,contacts

    def baseline(self, x, z, r, distances):
        value = self.native(x)
        for block,fit in self.corrections:
            weight = np.exp(-(distances-distances.min(axis=1,keepdims=True))/block['width'])
            weight /= weight.sum(axis=1,keepdims=True)
            amp = (1+(r/5.)**2)**(-block['decay']/2)
            if 'descriptor_window' in block:
                window = block['descriptor_window']
                v = np.linalg.norm(z[:,None]-np.asarray(window['centers'])[None],axis=-1)
                inn,out = np.asarray(window['inner']),np.asarray(window['outer'])
                amp *= 1-np.prod(switch((v-inn)/(out-inn)),axis=1)
            if 'radial_window' in block:
                lo,hi = block['radial_window']
                amp *= 1-np.prod(switch((distances-lo)/(hi-lo)),axis=1)
            value += fit.energy_values(z,amp[:,None]*weight)
        return value

    def __call__(self, geometries_angstrom):
        geometries = np.asarray(geometries_angstrom,float)
        if geometries.ndim!=3 or geometries.shape[1:]!=(self.record['atom_count'],3):
            raise ValueError('finite batched Cartesian geometries required')
        if not len(geometries):
            return np.empty(0)
        x = self.canonicalize(geometries)
        z,r,distances = self.descriptors(x)
        scalar = self.baseline(x,z,r,distances)
        a,c,p,_,_ = self.axis_atoms
        axis = unit(x[:,c]-x[:,a])
        normal = unit(np.cross(axis,x[:,p]-x[:,c]))
        r2 = x[:,self.right]-x[:,c,None]
        reflected = x.copy()
        reflected[:,self.right] -= 2*np.einsum('nij,nj->ni',r2,normal)[:,:,None]*normal[:,None]
        mirrored_z = self.descriptors(self.canonicalize(reflected))[0]
        parent_weight = np.ones(len(x))
        patch_weight = np.zeros(len(x))
        patch_value = np.zeros(len(x))
        for pos,desc in ((x,z),(reflected,mirrored_z)):
            direction = rigid_pose(pos,self.axis_atoms)[:,3:]
            for p in self.patches:
                q = chart(pos,p)
                d = np.linalg.norm(q-p['center'],axis=1)
                w = (1-switch((d-p['inner'])/(p['outer']-p['inner'])))
                w *= switch((direction@p['reference_direction']-.88)/.07)
                active = w>0.
                if not np.any(active):
                    continue
                s = np.linalg.norm(desc[active,None]-p['protected_descriptors'][None],axis=-1)
                w[active] *= np.prod(switch(s/.045),axis=1)
                parent_weight *= 1-w
                patch_weight += w
                patch_value[active] += w[active]*local_response(q[active],p)
        scalar = (parent_weight*scalar+patch_value)/(parent_weight+patch_weight)
        for center,radius,offset,slope in zip(self.centers,self.radii,self.offset,self.slopes,strict=True):
            delta = z-center
            d = np.linalg.norm(delta,axis=1)/radius
            active = d<1
            t = d[active]
            scalar[active] += (1-t)**6*(1+6*t+35*t*t/3)*(offset+delta[active]@slope)
        if self.shape_completion is not None:
            radial_gates = inner_residual_window(distances,*self.shape_interval)
            amplitude = 1-np.prod(1-radial_gates,axis=1)
            lower = self.shape_lower.smooth_values(capture_descriptors(x,self.record)[0],self.shape_width)
            deficit = self.shape_width*np.logaddexp(0.,(lower-scalar)/self.shape_width)
            scalar += self.shape_completion.energy_values(z,amplitude*deficit)
        return scalar
