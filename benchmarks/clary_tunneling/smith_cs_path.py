"""SMITH internal reaction surfaces with an explicit common Cs contract.

Construct the basis at the saddle, with the molecular plane (no atom
permutation) retained. Transport the frozen coordinate functions along the
path; never reimpose a higher endpoint symmetry. The transverse Hessian uses
Wilson derivatives including the nonstationary gradient correction.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.linalg import null_space
from matrix_smith import (write_reaction_path_build_sections_from_cartesian,build_gic_b_matrix,
                         curvilinear_hessian)
from h_ch4_internal_path import rigid_basis
from qualify_public_pes import gradient,hessian,EH_KCAL,BOHR_ANG


def build_cs_saddle_definition(xyz,symbols,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    source=directory/'saddle.xyz';target=directory/'saddle.xyzin'
    source.write_text(str(len(xyz))+'\nCommon Cs path symmetry\n'+'\n'.join(
        a+' '+' '.join(f'{v:.16g}' for v in row) for a,row in zip(symbols,xyz,strict=True))+'\n')
    definition=write_reaction_path_build_sections_from_cartesian(source,target,symmetry_group='Cs')
    validate_cs_definition(definition)
    return definition


def validate_cs_definition(definition):
    if definition.point_group.upper()!='CS' or not definition.symmetrize:
        raise ValueError('a symmetry-adapted SMITH definition with maximum group Cs is required')
    if definition.rank!=definition.target_rank or len(definition.gics)!=definition.rank:
        raise ValueError('a complete nonredundant SMITH basis is required')
    if any(g.irrep not in {"A'","A''"} for g in definition.gics):
        raise ValueError('Cs coordinate labels required throughout the path')


def wilson(definition,xyz):
    return np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=xyz).rows)


@dataclass
class SmithCsChart:
    """Frozen SMITH functions inverted within a local mass Eckart gauge."""
    definition: object
    reference: np.ndarray
    masses: np.ndarray

    def __post_init__(self):
        validate_cs_definition(self.definition)
        self.reference=np.asarray(self.reference,float).copy();self.masses=np.asarray(self.masses,float).copy()
        self.roots=np.repeat(np.sqrt(self.masses),3)
        frame=null_space(rigid_basis(self.reference,self.masses).T)
        self.embedding_directions=frame/self.roots[:,None]
        from matrix_smith import build_eckart_constrained_gic_chart
        self.native_chart=build_eckart_constrained_gic_chart(
            self.definition,self.reference,self.masses,tolerance=2e-12)
        self.q=self.native_chart.reference_values.copy()
        self.reduced_b=wilson(self.definition,self.reference)@self.embedding_directions
        if np.linalg.cond(self.reduced_b)>1e8:raise ValueError('ill-conditioned transported SMITH chart')

    def reconstruct(self,q):
        return self.native_chart.geometry_at_displacement_angstrom(np.asarray(q,float)-self.q)

    def jacobian(self,step=None):
        return self.embedding_directions@np.linalg.inv(self.reduced_b)


def cs_transverse_modes(pes,xyz,masses,definition,*,step=2e-4,b_step=2e-4):
    validate_cs_definition(definition)
    xyz=np.asarray(xyz,float);chart=SmithCsChart(definition,xyz,masses)
    A=chart.jacobian();wilson(definition,xyz)
    second_b=np.stack([(wilson(definition,xyz+e.reshape(xyz.shape))-
                        wilson(definition,xyz-e.reshape(xyz.shape)))/(2*b_step)
                       for e in np.eye(xyz.size)*b_step],axis=-1)
    second_b=.5*(second_b+second_b.swapaxes(1,2))
    gx=gradient(lambda v:pes(v.reshape(xyz.shape)),xyz.ravel(),h=step)
    gq=A.T@gx
    # Differentiate q[x(q)]=q twice: B*x_qq=-B_x[x_q,x_q].
    xqq=-np.einsum('ia,ajk,jb,kc->ibc',A,second_b,A,A)
    fq=curvilinear_hessian(hessian(pes,xyz,step),A,gx,second_back_transform=xqq)
    metric=(A*chart.roots[:,None]).T@(A*chart.roots[:,None])
    ev,u=np.linalg.eigh(metric);invroot=(u/np.sqrt(ev))@u.T
    normal=invroot@gq
    if np.linalg.norm(normal)<1e-9:raise ValueError('nonstationary path point required')
    U=null_space(normal[None,:]);values,vectors=np.linalg.eigh(U.T@invroot@fq@invroot@U)
    frequencies=np.sign(values)*np.sqrt(abs(values)*BOHR_ANG**2/EH_KCAL)*5140.4871437158
    return dict(frequencies_cm=frequencies,mass_weighted_vectors=chart.roots[:,None]*A@invroot@U@vectors,
        negative_mode_count=int(np.count_nonzero(values<0)),metric_condition=float(ev[-1]/ev[0]),
        partial_hessian=fq,gradient=gq,metric=metric,
        point_group=definition.point_group,coordinate_irreps=[g.irrep for g in definition.gics],
        definition='SMITH_ESALC_I_frozen_at_Cs_saddle',gradient_correction_included=True)
