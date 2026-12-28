"""Smooth coordination embedding energy for monometallic clusters.

E = sum_A [a CN_A + b (sqrt(1 + CN_A) - 1) + c CN_A**2], in eV.
The regularized square root is finite at zero coordination and leaves isolated
atoms unchanged. This nuclear contribution does not enter the SCC Hamiltonian.
"""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from .kernels import gfn2_coordination_sparse
from .gradients import (coordination_response_gradient_sparse,
                        coordination_number_directional_derivative_sparse,
                        coordination_response_hessian_vector_product_sparse)
from .parameters import EV_PER_HARTREE


@dataclass(frozen=True)
class CoordinationCohesion:
    linear_ev: float = 0.
    root_ev: float = 0.
    cutoff_bohr: float = 24.
    quadratic_ev: float = 0.
    radius_scale: float = 1.

    def __post_init__(self):
        for name in ('linear_ev','root_ev','cutoff_bohr','quadratic_ev','radius_scale'):
            value=float(getattr(self,name))
            if not np.isfinite(value):raise ValueError('Cohesion coefficients must be finite')
            object.__setattr__(self,name,value)
        if self.cutoff_bohr<=0:raise ValueError('Cohesion cutoff must be positive')
        if self.radius_scale<=0:raise ValueError('Cohesion radius scale must be positive')

    @property
    def is_zero(self):
        return self.linear_ev==0. and self.root_ev==0. and self.quadratic_ev==0.

    @property
    def content_sha256(self):
        payload=['smooth-root-cn-v1',self.linear_ev,self.root_ev,self.cutoff_bohr]
        if self.quadratic_ev:payload.extend(['quadratic-cn-v1',self.quadratic_ev])
        if self.radius_scale!=1.:payload.extend(['cohesion-radius-v1',self.radius_scale])
        return sha256(json.dumps(payload).encode()).hexdigest()

    def _coordination(self,coordinates_bohr,radii_bohr):
        x=np.asarray(coordinates_bohr,float);r=np.asarray(radii_bohr,float)
        if x.ndim!=2 or x.shape[1]!=3 or r.shape!=(len(x),):
            raise ValueError('Require natoms by three coordinates and one radius per atom')
        if not np.isfinite(x).all() or not np.isfinite(r).all() or np.any(r<=0):
            raise ValueError('Require finite coordinates and positive finite radii')
        r=r*self.radius_scale
        cn,_=gfn2_coordination_sparse(x,r,cutoff_bohr=self.cutoff_bohr)
        return x,r,cn

    def basis(self,coordinates_bohr,radii_bohr,*,include_quadratic=False):
        """Return linear/root bases, optionally CN squared, per eV coefficient."""
        x,r,cn=self._coordination(coordinates_bohr,radii_bohr)
        root=np.sqrt(1+cn)
        energies=np.array([cn.sum(),(cn/(root+1)).sum()])/EV_PER_HARTREE
        coefficients=(np.ones(len(cn)),.5/root)
        if include_quadratic:
            energies=np.r_[energies,(cn*cn).sum()/EV_PER_HARTREE]
            coefficients=(*coefficients,2*cn)
        gradients=np.stack([coordination_response_gradient_sparse(v/EV_PER_HARTREE,x,r,
            cutoff_bohr=self.cutoff_bohr) for v in coefficients])
        return energies,gradients

    def energy(self,coordinates_bohr,radii_bohr):
        _,_,cn=self._coordination(coordinates_bohr,radii_bohr)
        root=np.sqrt(1+cn)
        return float((self.linear_ev*cn.sum()
                      +self.root_ev*(cn/(root+1)).sum()
                      +self.quadratic_ev*(cn*cn).sum())/EV_PER_HARTREE)

    def energy_gradient(self,coordinates_bohr,radii_bohr):
        x,r,cn=self._coordination(coordinates_bohr,radii_bohr)
        root=np.sqrt(1+cn)
        energy=(self.linear_ev*cn.sum()+self.root_ev*(cn/(root+1)).sum()
                +self.quadratic_ev*(cn*cn).sum())/EV_PER_HARTREE
        derivative=(self.linear_ev+.5*self.root_ev/root+2*self.quadratic_ev*cn)/EV_PER_HARTREE
        gradient=coordination_response_gradient_sparse(derivative,x,r,cutoff_bohr=self.cutoff_bohr)
        return float(energy),gradient

    def hessian_vector(self,coordinates_bohr,direction_bohr,radii_bohr):
        x,r,cn=self._coordination(coordinates_bohr,radii_bohr)
        direction=np.asarray(direction_bohr,float)
        if direction.shape!=x.shape or not np.isfinite(direction).all():
            raise ValueError('Require a finite direction with the coordinate shape')
        first=(self.linear_ev+.5*self.root_ev/np.sqrt(1+cn)+2*self.quadratic_ev*cn)/EV_PER_HARTREE
        second=(-.25*self.root_ev/(1+cn)**1.5+2*self.quadratic_ev)/EV_PER_HARTREE
        cn_dot=coordination_number_directional_derivative_sparse(x,direction,r,cutoff_bohr=self.cutoff_bohr)
        return (coordination_response_hessian_vector_product_sparse(first,x,direction,r,cutoff_bohr=self.cutoff_bohr)
                +coordination_response_gradient_sparse(second*cn_dot,x,r,cutoff_bohr=self.cutoff_bohr))
