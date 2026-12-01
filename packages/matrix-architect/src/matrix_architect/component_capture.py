"""Resident conservative contact field assembled from supplied physical blocks.

Coordinates and grouping are supplied by chemical perception. Parameters are
frozen; evaluation performs no fitting or electronic calculation.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import erf

from .capture_batch import BOHR_ANGSTROM, mapped_sites, gaussian_charge_flow_components


def _unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


class ComponentCaptureInteraction:
    def __init__(self, record):
        if record.get('schema') != 'matrix.architect.component_capture.v1':
            raise ValueError('unsupported component capture field')
        self.record = json.loads(json.dumps(record))
        self.r = self.record
        self.native = self.r['native_geometry']
        from .capture_batch import capture_implementation_identity
        identity = capture_implementation_identity()+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.implementation_id = hashlib.sha256(identity.encode()).hexdigest()
        self.parameter_id = hashlib.sha256(json.dumps(self.record, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        self.potential_id = hashlib.sha256((self.implementation_id+self.parameter_id).encode()).hexdigest()
        self.hb = []
        from matrix_zaff.construction import DirectionalExpPEInteraction, ResolvedDirectionalExpPEContacts
        for term in self.r['hydrogen_bonds']:
            orbit = term['orbit']
            owner = ResolvedDirectionalExpPEContacts(tuple(DirectionalExpPEInteraction(
                'hydrogen_bond', 'candidate', d, 'candidate', h, 'candidate', a,
                1./len(orbit), term['rmin_angstrom'], 12., term['power'])
                for d, h, a in orbit), 'frozen component contact orbit')
            self.hb.append((term['coefficient'], owner))
        self.completion = None
        if 'positive_shape_completion' in self.r:
            from .positive_completion import ProtectedGapCompletion, ForceCompatibleLowerEnvelope
            self.completion = ProtectedGapCompletion.from_dict(self.r['positive_shape_completion']['field'])
            self.shape_prior = ForceCompatibleLowerEnvelope.from_dict(self.r['shape_reference'])

    def _frame(self, x):
        o, a, p, _, _ = self.r['angular_frame_atoms']
        u = _unit(x[:, a]-x[:, o])
        v = x[:, p]-x[:, o]
        v = _unit(v-u*(v*u).sum(-1)[:, None])
        return u, v, np.cross(u, v)

    def _mirror(self, x):
        o = self.r['angular_frame_atoms'][0]
        n = self._frame(x)[2]
        y = x-2*((x-x[:, o, None])*n[:, None]).sum(-1)[:, :, None]*n[:, None]
        return y[:, self.r['reflection_atom_permutation']]

    def _coordinates(self, x):
        o, _, _, approach, tip = self.r['angular_frame_atoms']
        basis = np.stack(self._frame(x), axis=1)
        return np.einsum('nai,nki->nak', x[:, [approach, tip]]-x[:, o, None], basis).reshape(-1, 6)

    def _common(self, x):
        r = self.r
        sites = mapped_sites(x, self.native['site_recipes'])
        pairs = np.asarray(r['mapped_pairs'])
        distance = np.linalg.norm(sites[:, pairs[:, 0]]-sites[:, pairs[:, 1]], axis=2)
        rb = distance/BOHR_ANGSTROM
        widths = np.asarray(self.native['site_widths_bohr'])
        sigma = np.sqrt(2*(widths[pairs[:, 0]]**2+widths[pairs[:, 1]]**2))
        energy = (erf(rb/sigma)/rb)@np.asarray(r['gaussian_pair_products'])
        _, induction, _ = gaussian_charge_flow_components(sites, self.native)
        energy += r['native_induction_scale']*induction
        atoms = np.asarray(self.native['pair_atoms'])
        ra = np.linalg.norm(x[:, atoms[:, 0]]-x[:, atoms[:, 1]], axis=2)
        energy -= np.sum(np.asarray(self.native['c6_coefficients'])[self.native['pair_groups']]
                         /(ra**2+2.25)**3, axis=1)
        sources = np.asarray(r['source_sites'])
        _, _, _, approach, tip = r['angular_frame_atoms']
        delta = x[:, approach, None]-sites[:, sources]
        rr = np.linalg.norm(delta, axis=2)
        rv = delta/rr[:, :, None]
        uv = _unit(x[:, tip]-x[:, approach])
        e1, e2, _ = self._frame(x)
        features = np.stack(((rv*e1[:, None]).sum(-1), (rv*e2[:, None]).sum(-1),
            np.broadcast_to((uv*e1).sum(-1)[:, None], rr.shape),
            np.broadcast_to((uv*e2).sum(-1)[:, None], rr.shape),
            (rv*uv[:, None]).sum(-1), 3/np.sqrt(rr**2+9)), axis=2)
        monomials = np.concatenate((features, np.stack(
            [features[:, :, i]*features[:, :, j] for i in range(6) for j in range(i, 6)], axis=2)), axis=2)
        theta = np.asarray(r['angular_parameters']).reshape(5, -1, 27)
        local = theta[:, r['angular_site_classes']]
        multiplier = np.exp(3*np.tanh(np.einsum('nsp,ksp->nks', monomials, local)/3))
        energy += np.sum((3/ra)**12*multiplier[:, 0, r['atomic_source_indices']]
                         *np.asarray(r['atomic_repulsion_coefficients']), axis=1)
        for k, beta in enumerate((1., 2., 4., 6.)):
            energy += np.sum(np.exp(-beta*(distance-2))
                *multiplier[:, k+1, r['mapped_source_indices']]
                *np.asarray(r['mapped_repulsion_coefficients'])[k], axis=1)
        for k, beta in enumerate((1., 2.)):
            z = np.exp(-beta*(distance-2))
            energy += (z*z-2*z)@np.asarray(r['mapped_morse_coefficients'])[k]
        for coefficient, owner in self.hb:
            energy += coefficient*owner.energies(sites, np.empty((0, 3)), radial_evaluation='analytic')
        return energy

    def _polarization(self, x):
        r = self.r
        sites = mapped_sites(x, self.native['site_recipes'])
        _, _, _, approach, tip = r['angular_frame_atoms']
        source = np.asarray(r['source_sites'])
        charge = np.asarray(r['isolated_charges'])
        widths = np.asarray(self.native['site_widths_bohr'])
        u = _unit(x[:, tip]-x[:, approach])
        P = np.eye(3)[None]-u[:, :, None]*u[:, None, :]
        delta = sites[:, source]-x[:, approach, None]
        rr = np.linalg.norm(delta, axis=2)
        hat = delta/rr[:, :, None]
        v = np.einsum('nij,naj->nai', P, hat)
        T = v[:, :, :, None]*v[:, :, None, :]-.5*(v*v).sum(-1)[:, :, None, None]*P[:, None]
        tensors = []
        classes = np.asarray(r['polarization_source_classes'])
        for beta in (1., 2., 4., 6.):
            for c in range(r['polarization_class_count']):
                take = classes == c
                tensors.append(np.sum(np.exp(-beta*(rr[:, take]-2))[:, :, None, None]*T[:, take], axis=1))
        rb = rr/BOHR_ANGSTROM
        sigma = np.sqrt(2*(widths[source]**2+widths[approach]**2))
        p = 2/np.sqrt(np.pi)/sigma*np.exp(-(rb/sigma)**2)
        er = erf(rb/sigma)
        hess = -2*p/sigma**2-3*p/rb**2+3*er/rb**3
        tensors.append(np.sum((charge[source]*hess)[:, :, None, None]*T, axis=1))
        E = np.einsum('na,nai->ni', (er/rb**2-p/rb)*charge[source], hat)
        parallel = (E*u).sum(-1)
        Ep = E-u*parallel[:, None]
        tensors.append(Ep[:, :, None]*Ep[:, None, :]-.5*(Ep*Ep).sum(-1)[:, None, None]*P)
        weights = .001*np.asarray(r['state_tensor_parameters'])/np.asarray(r['state_tensor_normalization'])
        A = np.einsum('npij,p->nij', np.stack(tensors, axis=1), weights)
        origin = r['angular_frame_atoms'][0]
        R2 = ((x[:, approach]-x[:, origin])**2).sum(-1)
        eps = 1e-8*(9/(9+R2))**2
        scale = np.sqrt(eps**2+.5*(A*A).sum(axis=(1, 2)))
        projector = .5*P-A/(2*scale[:, None, None])
        axial = -.5*parallel**2
        perp = -.5*(Ep*Ep).sum(-1)
        n = -.5*np.einsum('ni,nij,nj->n', E, projector, E)
        components = [axial, n, perp-n]
        atoms = np.asarray(r['polarizable_atoms'])
        radical = np.asarray(r['radical_charge_atoms'])
        delta = x[:, atoms, None]-x[:, None, radical]
        ra = np.linalg.norm(delta, axis=3)
        rb = ra/BOHR_ANGSTROM
        sigma = np.sqrt(2*(widths[atoms, None]**2+widths[None, radical]**2))
        p = 2/np.sqrt(np.pi)/sigma*np.exp(-(rb/sigma)**2)
        EA = np.sum(((erf(rb/sigma)/rb**2-p/rb)*charge[radical])[:, :, :, None]
                    *delta/ra[:, :, :, None], axis=2)
        for c in range(r['reciprocal_class_count']):
            take = np.asarray(r['polarizable_atom_classes']) == c
            components.append(-.5*(EA[:, take]**2).sum(axis=(1, 2)))
        I = np.stack(components, axis=1)
        mix = r['electronic_mixing']
        a, b = mix['atoms']
        R = np.linalg.norm(x[:, a]-x[:, b], axis=1)
        z = mix['scale_angstrom']/(R+mix['scale_angstrom'])
        from math import comb
        coefficients = mix['coefficients']
        degree = len(coefficients)-1
        lam = sum(c*comb(degree, k)*z**k*(1-z)**(degree-k)
                  for k, c in enumerate(coefficients))
        weights = np.asarray(r['state_induction_coefficients'])
        return (1-lam)*(I@weights[0])+lam*(I@weights[1])

    def _residual(self, x):
        r = self.r['residual']
        q = self._coordinates(x)
        centers = np.asarray(r['centers'])
        ce = np.asarray(r['energy_coefficients'])
        cg = np.asarray(r['coordinate_coefficients'])
        metric = np.asarray(r['metric'])
        mix = r['mixture']
        amplitude = (1+(q[:, :3]**2).sum(-1)/9)**-4/r['envelope_normalization']
        result = np.zeros(len(q))
        for sign in np.asarray(r['symmetry_signs']):
            delta = q[:, None]-centers[None]*sign
            scaled = delta*metric
            t = (delta*scaled).sum(-1)
            ar = np.sqrt(5*np.maximum(t, 0))
            exponential = np.exp(-ar)
            gaussian = np.exp(-.5*t)
            kernel = (1-mix)*gaussian+mix*(1+ar+5*t/3)*exponential
            first = (1-mix)*gaussian+mix*(5/3)*(1+ar)*exponential
            result += kernel@ce+np.sum(first*np.einsum('nmp,mp->nm', scaled, cg*sign), axis=1)
        return r['scale_hartree']*amplitude*result

    def __call__(self, geometries_angstrom):
        x = np.asarray(geometries_angstrom, float)
        if x.ndim != 3 or x.shape[1:] != (self.r['atom_count'], 3) or not np.isfinite(x).all():
            raise ValueError('finite batched Cartesian geometries required')
        out = np.empty(len(x))
        for start in range(0, len(x), 128):
            block = x[start:start+128]
            energy = (.5*(self._common(block)+self._common(self._mirror(block)))
                      +self._polarization(block)+self._residual(block))
            if self.completion is not None:
                from .capture_batch import capture_descriptors
                spec = self.r['positive_shape_completion']
                q = self._coordinates(block)
                lower = self.shape_prior.values(capture_descriptors(block, self.r)[0])
                width = spec['deficit_width_hartree']
                amplitude = (1+(q[:, :3]**2).sum(-1)/9)**-spec['envelope_power']
                deficit = width*np.logaddexp(0., (lower-energy)/width)
                energy += self.completion.energy_values(q, amplitude)*deficit
            out[start:start+128] = energy
        return out
