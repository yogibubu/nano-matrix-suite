"""Fitting responses composed from existing physical ZAFF scalar kernels.

No coordinate perception, geometry generator, derivative engine or fitter.
Primitive B/B-prime and the product rule are delegated to existing owners.
Each supporting bond occurs once, independently of the polynomial power.
"""
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from matrix_chem import Primitive, eval_primitives, primitive_b_matrix, BOHR_TO_ANGSTROM
from matrix_zaff.bonded import (ScalarDerivatives, CosineSeriesAngleShape,
    EvenOutOfPlanePolynomial, CenteredPeriodicTorsionCoordinate, _product_term_derivatives)
from matrix_zaff.radial import SignedInversePowerPotential
from matrix_zaff.seed_runtime import _bond_support_from_record, _internal_term_hessian_vector_product


class NativeProductResponse:
    """Native primitive products with the compiled field's radial supports.

    Bond factors use the owner's signed inverse-power evaluator; angles use
    its cosine series; reflection-even out-of-plane factors use sin²(chi).
    The latter has local degree two, not one. These are response functions
    added to a frozen full molecular parent, not a new transferable field.
    """
    def __init__(self, model, reference_A, *, degree=4, maximum_primitive_order=3,
                 coordinate_scale=.1, identical_atom_permutations=None,
                 isolated_stretch_policy='vanishing_residual',functional_center_policy='individual_reference',
                 reference_jet_compensation=False, maximum_support_atoms=None, include_torsional_primitives=False):
        self.reference=np.asarray(reference_A,float)
        self.scale=float(coordinate_scale)
        if isolated_stretch_policy not in {'vanishing_residual','finite_dissociation'}:
            raise ValueError('Explicit isolated-stretch policy required')
        self.isolated_stretch_policy=isolated_stretch_policy
        if not self.scale>0:raise ValueError('Positive coordinate scale required')
        self.primitives=[];self.supports=[];support_records={}
        for group in ('angles','out_of_planes','torsions'):
            for record in model.get(group,[]):
                atoms=record['atoms']
                bonds=(list(zip(atoms[:-1],atoms[1:])) if group=='torsions' else
                       [(atoms[0],x) for x in atoms[1:]] if group=='out_of_planes' else
                       [(atoms[0],atoms[1]),(atoms[1],atoms[2])])
                for bond,factor in zip(bonds,record['radial_factors'],strict=True):
                    key=tuple(sorted(bond))
                    if key in support_records and support_records[key]!=factor:
                        raise ValueError('Inconsistent compiled radial support')
                    support_records[key]=factor
        specifications=[]
        for record in model['bonds']:
            atoms=tuple(record['atoms']);key=tuple(sorted(atoms))
            specifications.append(('bond',atoms,[key],1))
        for record in model['angles']:
            atoms=tuple(record['atoms'])
            if record.get('linear_bend'):raise ValueError('Use existing transverse linear-bend kernels')
            specifications.append(('angle',atoms,[tuple(sorted(atoms[:2])),tuple(sorted(atoms[1:]))],1))
        for record in model.get('out_of_planes',[]):
            atoms=tuple(record['atoms'])
            specifications.append(('out_of_plane',atoms,[tuple(sorted((atoms[0],x))) for x in atoms[1:]],2))
        if include_torsional_primitives:
            for record in model.get('torsions',[]):
                atoms=tuple(record['atoms'])
                specifications.append(('dihedral',atoms,[tuple(sorted(pair)) for pair in zip(atoms[:-1],atoms[1:])],1))
        for kind,atoms,bonds,weight in specifications:
            self.primitives.append(Primitive(kind,atoms));self.supports.append(tuple(bonds))
        refs=eval_primitives(self.primitives,self.reference)
        self.permutations=tuple(np.asarray(p,int) for p in (identical_atom_permutations or [range(len(reference_A))]))
        for p in self.permutations:
            if sorted(p.tolist())!=list(range(len(reference_A))) or any(model['atoms'][i]!=model['atoms'][j] for i,j in enumerate(p)):
                raise ValueError('Invalid identical-atom permutation')
        if functional_center_policy not in {'individual_reference','permutation_orbit_mean'}:
            raise ValueError('Unknown functional-center policy')
        if functional_center_policy=='permutation_orbit_mean':
            from .compiler import _normalized_primitive_signature
            groups={}
            for i,primitive in enumerate(self.primitives):
                key=min(_normalized_primitive_signature(primitive.kind,
                    tuple(int(p[a]) for a in primitive.atoms),int(getattr(primitive,'mode',0))) for p in self.permutations)
                groups.setdefault(key,[]).append(i)
            # Share FUNCTION parameters for identical primitive orbits. No
            # Cartesian reference geometry or observation is symmetrized.
            for indices in groups.values():refs[indices]=float(np.mean(refs[indices]))
        self.functional_centers=np.asarray(refs).copy()
        self.kernels=[];self.weights=[]
        for (kind,atoms,bonds,weight),q in zip(specifications,refs,strict=True):
            if kind=='bond':kernel=SignedInversePowerPotential(q,q,(1.,),(-q,))
            elif kind=='angle':kernel=CosineSeriesAngleShape(q,(1,2,3),(-1/np.sin(q),0.,0.))
            elif kind=='dihedral':kernel=CenteredPeriodicTorsionCoordinate(float(q))
            else:kernel=EvenOutOfPlanePolynomial(c2=1.)
            self.kernels.append(kernel);self.weights.append(weight)
        self.bond_index={tuple(sorted(p.atoms)):i for i,p in enumerate(self.primitives) if p.kind=='bond'}
        self.radial={key:_bond_support_from_record(value) for key,value in support_records.items()}
        self.terms=[]
        if maximum_support_atoms is not None and (type(maximum_support_atoms)!=int or maximum_support_atoms<2):
            raise ValueError('Native support atom budget must be at least two')
        for count in range(1,degree+1):
            for factors in itertools.combinations_with_replacement(range(len(refs)),count):
                if sum(self.weights[i] for i in factors)>degree or len(set(factors))>maximum_primitive_order:continue
                if maximum_support_atoms is not None and len(set(factors))>=3 and len({a for i in factors for a in self.primitives[i].atoms})>maximum_support_atoms:continue
                bonds=tuple(sorted({b for i in factors for b in self.supports[i]}))
                if (isolated_stretch_policy=='finite_dissociation' and len(set(factors))==1
                        and self.primitives[factors[0]].kind=='bond'):
                    bonds=()
                if any(b not in self.radial or b not in self.bond_index for b in bonds):
                    raise ValueError('Every correction needs existing compiled bond support')
                self.terms.append((factors,bonds))
        self.labels=tuple('native_'+str(i) for i in range(len(self.terms)))
        self.term_supports={label:tuple(str(j) for j in sorted(set(t[0]))) for label,t in zip(self.labels,self.terms)}
        self.radial_dependencies={label:tuple(bonds) for label,(_,bonds) in zip(self.labels,self.terms)}
        self.permutations=tuple(np.asarray(p,int) for p in (identical_atom_permutations or [range(len(reference_A))]))
        for p in self.permutations:
            if sorted(p.tolist())!=list(range(len(reference_A))) or any(model['atoms'][i]!=model['atoms'][j] for i,j in enumerate(p)):
                raise ValueError('Invalid identical-atom permutation')

        self.reference_compensation={}
        if reference_jet_compensation:
            if isolated_stretch_policy!='vanishing_residual':raise ValueError('Jet compensation requires supported corrections')
            from matrix_qm.surface_fit import fit_architect_linear_response_columns
            ee,gg,hh=self._symmetrized_evaluate(self.reference,True)
            lower=[i for i,t in enumerate(self.terms) if sum(self.weights[k] for k in t[0])<=2]
            scale=self.scale/BOHR_TO_ANGSTROM
            jet=np.vstack((ee[None,:],scale*gg,scale**2*hh.reshape(-1,len(ee))))
            higher=[i for i,t in enumerate(self.terms) if sum(self.weights[k] for k in t[0])>=3]
            fitted=fit_architect_linear_response_columns(jet[:,lower],jet[:,higher],rcond=1e-10)
            for column,i in enumerate(higher):
                term=self.terms[i]
                # Every compensator carries the ORIGINAL support as well as
                # its own. Reference subtraction cannot leave a mixed-term
                # contribution alive when a defining bond dissociates.
                self.reference_compensation[term]=tuple((
                    (self.terms[j][0],tuple(sorted(set(self.terms[j][1])|set(term[1])))),float(value))
                    for j,value in zip(lower,fitted[:,column]) if value!=0.)

    def _evaluate(self,xyz,hessian):
        xyz=np.asarray(xyz,float);n=xyz.size;p=len(self.primitives)
        values=eval_primitives(self.primitives,xyz);b=primitive_b_matrix(self.primitives,xyz)
        bp=np.zeros((p,n,n)) if hessian else None
        if hessian:
            for i,primitive in enumerate(self.primitives):
                for j in range(n):
                    direction=np.zeros(n);direction[j]=1.
                    bp[i,:,j]=_internal_term_hessian_vector_product((primitive,),np.ones(1),np.zeros((1,1)),xyz,direction)
        jets=[]
        for q,kernel,weight in zip(values,self.kernels,self.weights,strict=True):
            v=kernel.derivatives(float(q));value=v.value if hasattr(v,'value') else v.energy
            divisor=self.scale**weight
            jets.append(ScalarDerivatives(value/divisor,v.first/divisor,v.second/divisor))
        e=np.zeros(len(self.terms));g=np.zeros((n,len(self.terms)))
        h=np.zeros((n,n,len(self.terms))) if hessian else None
        for column,(factors,bonds) in enumerate(self.terms):
            indices=list(factors)+[self.bond_index[key] for key in bonds]
            local=[jets[i] for i in factors]+[self.radial[key].derivatives(float(values[self.bond_index[key]])) for key in bonds]
            v=_product_term_derivatives(tuple(local[:-1]),local[-1],1.)
            local_b=b[indices]
            e[column]=v.energy;g[:,column]=local_b.T@v.gradient*BOHR_TO_ANGSTROM
            if hessian:
                h[:,:,column]=(local_b.T@v.hessian@local_b)*BOHR_TO_ANGSTROM**2+np.einsum('i,ijk->jk',v.gradient,bp[indices])
        return e,g,h

    def _symmetrized_evaluate(self,xyz,hessian):
        e=g=h=None
        for perm in self.permutations:
            a,b,c=self._evaluate(np.asarray(xyz)[perm],hessian)
            indices=np.array([[3*i+j for j in range(3)] for i in perm]).ravel()
            back=np.empty_like(b);back[indices]=b
            if hessian:
                hc=np.empty_like(c);hc[np.ix_(indices,indices)]=c
            e=a/len(self.permutations) if e is None else e+a/len(self.permutations)
            g=back/len(self.permutations) if g is None else g+back/len(self.permutations)
            if hessian:h=hc/len(self.permutations) if h is None else h+hc/len(self.permutations)
        return e,g,h


    def evaluate(self,xyz,*,hessian=False):
        """Existing supported kernels with optional supported reference compensation."""
        ee,gg,hh=self._symmetrized_evaluate(xyz,hessian)
        if not self.reference_compensation:return ee,gg,hh
        terms=self.terms
        extra=tuple(dict.fromkeys(t for term in terms for t,_ in self.reference_compensation.get(term,())))
        if not extra:return ee,gg,hh
        slots={t:i for i,t in enumerate(extra)};matrix=np.zeros((len(extra),len(terms)))
        for j,term in enumerate(terms):
            for t,value in self.reference_compensation.get(term,()):matrix[slots[t],j]+=value
        try:
            self.terms=list(extra);le,lg,lh=self._symmetrized_evaluate(xyz,hessian)
        finally:self.terms=terms
        return ee-le@matrix,gg-lg@matrix,(None if hh is None else hh-np.einsum('abi,ij->abj',lh,matrix))


def load_native_product_evaluator(path, *, coordinate_frame="archived_input"):
    """Load a separately saved current-owner candidate; no physical adoption."""
    from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime
    record=dict(path) if isinstance(path,dict) else json.loads(Path(path).read_text())
    from .native_parent_contract import validate_native_parent_contract
    validate_native_parent_contract(record)
    if coordinate_frame not in {'archived_input','reference'}:raise ValueError('Unknown coordinate frame')
    parent=(canonical_nonbonded_evaluator(record['canonical_anchor'],record['parent_model'],record['atomic_numbers'],
        radial_components=record.get('physical_radial_components',()))
        if 'canonical_anchor' in record else ZaffSeedDynamicsRuntime(record['parent_model']))
    if record.get('frozen_parent_artifact') is not None:
        parent=load_native_product_evaluator(record['frozen_parent_artifact'],coordinate_frame='reference')
    elif record.get('frozen_parent_candidate'):
        import hashlib
        source=Path(record['frozen_parent_candidate'])
        if hashlib.sha256(source.read_bytes()).hexdigest()!=record['frozen_parent_candidate_sha256']:raise ValueError('Frozen parent identity differs')
        parent=load_native_product_evaluator(source,coordinate_frame='reference')
    if record.get('canonical_field') is not None and not record.get('frozen_parent_artifact'):
        from .model import evaluate_force_field, ZaffForceField
        field=ZaffForceField.from_dict(record['canonical_field'])
        parent=SimpleNamespace(energy_gradient_hessian=lambda xyz:evaluate_force_field(field,xyz))
    response=NativeProductResponse(record['parent_model'],record['reference_A'],
        **record['response_options'])
    response.terms=[response.terms[i] for i in record['selected_columns']]
    coefficients=np.asarray(record['coefficients_Eh'],float)
    if coefficients.shape!=(len(response.terms),):raise ValueError('Response/coefficients differ')
    frame=record.get('input_frame') if coordinate_frame=='archived_input' else None;rotation=np.eye(3) if frame is None else np.array(frame['proper_rotation'])
    transform=np.kron(np.eye(len(response.reference)),rotation.T)
    lower=record.get('frozen_parent_response')
    if lower is not None:
        lower_response=NativeProductResponse(record['parent_model'],record['reference_A'],**lower['response_options'])
        lower_response.terms=[lower_response.terms[i] for i in lower['selected_columns']]
        lower_coefficients=np.asarray(lower['coefficients_Eh'])
    def evaluate(xyz):
        if frame is not None:xyz=(np.asarray(xyz)-frame['source_center_A'])@rotation+frame['target_center_A']
        value=(parent(xyz) if callable(parent) else parent.energy_gradient_hessian(xyz))
        e,g,h=response.evaluate(xyz,hessian=True)
        if lower is not None:
            le,lg,lh=lower_response.evaluate(xyz,hessian=True)
            value=SimpleNamespace(energy_hartree=float(value.energy_hartree+le@lower_coefficients),
                gradient_hartree_per_bohr=value.gradient_hartree_per_bohr.reshape(-1)+lg@lower_coefficients,
                hessian_hartree_per_bohr2=value.hessian_hartree_per_bohr2+np.einsum('ijk,k->ij',lh,lower_coefficients))
        return SimpleNamespace(energy_hartree=float(value.energy_hartree+record['energy_offset_Eh']+e@coefficients),
            gradient_hartree_per_bohr=transform.T@(value.gradient_hartree_per_bohr.reshape(-1)+g@coefficients),
            hessian_hartree_per_bohr2=transform.T@(value.hessian_hartree_per_bohr2+np.einsum('ijk,k->ij',h,coefficients))@transform)
    return evaluate


def canonical_nonbonded_evaluator(anchor, model, atomic_numbers, *, radial_components=()):
    """Restore the exact nonbonded partition serialized by the QM compiler.

    Bonded seed functions are NOT evaluated. This is the existing analytic
    nonbonded E/G/H API, with the compiler's frozen charges and parameters.
    Optional declared radial components use existing scalar and Cartesian
    chain-rule APIs; their isolated qualification does not qualify the sum.
    """
    from matrix_zaff.nonbonded import architect_nonbonded_cartesian_hessian_components
    from matrix_zaff.radial import InversePowerStretchPotential
    metadata=anchor['metadata'];p=metadata['nonbonded_parameters']
    bonds=tuple(tuple(int(a)+1 for a in row['atoms']) for row in model['bonds'])
    enabled=set(metadata['nonbonded_subtraction'])
    primitives=tuple(Primitive('bond',tuple(row['atoms'])) for row in radial_components)
    potentials=tuple(InversePowerStretchPotential(**row['potential']) for row in radial_components)
    def evaluate(xyz):
        value=architect_nonbonded_cartesian_hessian_components(np.asarray(xyz)/BOHR_TO_ANGSTROM,
            tuple(atomic_numbers),bonds,charges=np.asarray(metadata['atomic_charges_e']),
            charge_source=metadata['charge_source'],electrostatic='ELECTROSTATIC' in enabled,
            uff_vdw=any('EXPPE' in s for s in enabled),vdw_model=p['vdw_model'],
            one_four_scale=p['legacy_topological_pair_scale_ignored'],
            vdw_radius_scale=p['vdw_radius_scale'],vdw_well_depth_scale=p['vdw_well_depth_scale'],
            vdw_damping_scale=p['vdw_damping_scale'],vdw_damping_exponent=p['vdw_damping_exponent'],
            electrostatic_model=p['electrostatic_model'],electrostatic_gaussian_width_scale=p['electrostatic_gaussian_width_scale'],
            topology_scaling='collective_all_pairs')
        energy=value.total_energy;gradient=value.total_gradient.reshape(-1);hessian=value.total.copy()
        if primitives:
            jets=[p.derivatives(q) for p,q in zip(potentials,eval_primitives(primitives,xyz))]
            gi=np.array([row.first for row in jets]);hi=np.diag([row.second for row in jets])
            energy+=sum(j.energy+record['reference_energy_offset_Eh'] for j,record in zip(jets,radial_components))
            gradient=gradient+BOHR_TO_ANGSTROM*primitive_b_matrix(primitives,xyz).T@gi
            # Delegate the complete Cartesian chain rule to the runtime owner.
            for column in range(np.asarray(xyz).size):
                direction=np.zeros(np.asarray(xyz).size);direction[column]=1.
                hessian[:,column]+=_internal_term_hessian_vector_product(primitives,gi,hi,xyz,direction)
        return SimpleNamespace(energy_hartree=energy,gradient_hartree_per_bohr=gradient,hessian_hartree_per_bohr2=hessian)
    return evaluate


def native_response_symmetry_projector(response, operations):
    """Project native columns with frozen ORACLE operations, without new E/G/H.

    Signed dihedral factors are odd under improper spatial operations. Other
    existing factors are polar scalars or even out-of-plane functions. The
    atom mapping permutes primitive identifiers and their supporting bonds.
    Only identical projected columns are collapsed; primitive order is kept.
    """
    from scipy.sparse import csc_matrix
    from matrix_chem.symmetry import cartesian_operation_matrix
    from .compiler import _normalized_primitive_signature
    ops=tuple(operations)
    if not ops:raise ValueError('Frozen molecular operations required')
    def signature(primitive,atoms):
        # The displaced atom in an out-of-plane ANGLE is distinguished.
        # Swapping only its plane-defining arms changes its sign; cycling
        # all three outer atoms generally changes its magnitude.
        if primitive.kind=='out_of_plane':return (primitive.kind,atoms[0],atoms[1],*sorted(atoms[2:]))
        return _normalized_primitive_signature(primitive.kind,atoms,int(getattr(primitive,'mode',0)))
    signatures={signature(p,p.atoms):i for i,p in enumerate(response.primitives)}
    term_index={term:i for i,term in enumerate(response.terms)}
    accum=[{} for _ in response.terms]
    center=response.reference.mean(0);flat=(response.reference-center).ravel()
    for operation in ops:
        permutation=np.array(operation.permutation,int)
        if min(permutation)==1:permutation=permutation-1
        rotation=np.array(operation.rotation,float)
        action=cartesian_operation_matrix(rotation,permutation,natoms=len(response.reference))
        if np.max(abs(action@flat-flat))>1e-7:
            raise ValueError('Frozen symmetry operation does not stabilize this reference/frame')
        parity=1 if np.linalg.det(rotation)>0 else -1
        mapped=[]
        for primitive in response.primitives:
            key=signature(primitive,tuple(int(permutation[j]) for j in primitive.atoms))
            if key not in signatures:raise ValueError('Native primitive catalog is not symmetry closed')
            mapped.append(signatures[key])
        for j,(factors,bonds) in enumerate(response.terms):
            target=(tuple(sorted(mapped[k] for k in factors)),tuple(sorted(tuple(sorted((int(permutation[a]),int(permutation[b])))) for a,b in bonds)))
            if target not in term_index:raise ValueError('Native product/support catalog is not symmetry closed')
            i=term_index[target];sign=parity**sum(response.primitives[k].kind=='dihedral' for k in factors)
            accum[j][i]=accum[j].get(i,0.)+sign/len(ops)
    rows=[];cols=[];values=[];representatives=[];seen=set()
    for j,entry in enumerate(accum):
        entry={i:v for i,v in entry.items() if abs(v)>1e-14}
        if not entry:continue
        sign=1. if entry[min(entry)]>0 else -1.
        signature=tuple((i,round(v*sign,12)) for i,v in sorted(entry.items()))
        if signature in seen:continue
        seen.add(signature);column=len(representatives);representatives.append(j)
        for i,value in entry.items():rows.append(i);cols.append(column);values.append(value)
    matrix=csc_matrix((values,(rows,cols)),shape=(len(response.terms),len(representatives)))
    return matrix,tuple(representatives)
