"""Protected completion of fitted native anharmonic couplings.

The added energy is (exp(-s**3/r**6)-1)*DeltaV, where s is a smooth,
dimensionless native squared distance and DeltaV starts at degree three.
Consequently the addition starts at degree nine: the frozen local four-jet
is unchanged. This is a completion of the native functions, not a new QFF
fit, a Cartesian polynomial tail, or an acquisition of electronic points.
"""
import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_chem.primitive_coordinates import eval_primitives, primitive_b_matrix
from .native_pic_field import NativePicField, NativePicPoint


class NativeCouplingCompletedField:
    """Frozen native parent plus smoothly damped native anharmonic correction."""

    def __init__(self, fitted, *, baseline_correction_count, factor_scales, radius,
                 preserve_nonnegative_terms=False):
        from .native_local_completion import reference_vanishing_order
        if not isinstance(fitted, NativePicField):
            raise TypeError('a resident native fitted field is required')
        count = baseline_correction_count
        scales = np.asarray(factor_scales, float)
        if (isinstance(count, bool) or not isinstance(count, int)
                or not 0 <= count < len(fitted.corrections)
                or scales.shape != (len(fitted.primitives),)
                or not np.all(np.isfinite(scales)) or np.any(scales <= 0)
                or not np.isfinite(radius) or radius <= 0 or not isinstance(preserve_nonnegative_terms,bool)):
            raise ValueError('valid frozen-parent split, native scales and positive radius required')
        if any(reference_vanishing_order(c.factors, fitted.primitives) < 3
               for c in fitted.corrections[count:]):
            raise ValueError('only cubic and higher native corrections may be completed')
        self.fitted = fitted
        safe = tuple(c for c in fitted.corrections[count:] if preserve_nonnegative_terms
                     and c.coefficient >= 0 and all(t.power%2==0 for t in c.factors))
        unsafe = tuple(c for c in fitted.corrections[count:] if not (preserve_nonnegative_terms
                       and c.coefficient >= 0 and all(t.power%2==0 for t in c.factors)))
        self.baseline = NativePicField(fitted.primitives, fitted.field,
            fitted.nonbonded_evaluator, corrections=fitted.corrections[:count]+safe,
            energy_offset_hartree=fitted.energy_offset_hartree, metadata=fitted.metadata)
        from dataclasses import replace
        self.delta = NativePicField(fitted.primitives,replace(fitted.field,retained_couplings=()),
            fitted.nonbonded_evaluator,corrections=unsafe)
        self.coupling_completion = dict(baseline_correction_count=count,
            factor_scales=scales.tolist(), radius=float(radius),preserve_nonnegative_terms=preserve_nonnegative_terms)
        self.scales = scales.copy()
        self.radius = float(radius)
        self.metadata = dict(fitted.metadata, protected_coupling_completion=dict(
            **self.coupling_completion, leading_added_energy_order=9,
            reference_derivatives_preserved_through_order=4,
            frozen_nonbonded_unchanged=True, external_electronic_points_used=0,
            preserved_nonnegative_even_corrections=len(safe),completed_corrections=len(unsafe),
            form='DeltaV*(exp(-(native_squared_distance/radius**2)**3)-1)',
            physical_field_qualified=False))
        self.schema = 'matrix.architect.native_pic_completed.v1'

    def __getattr__(self, name):
        return getattr(self.fitted, name)

    def _switch(self, xyz, *, derivatives=0):
        q = eval_primitives(self.primitives, xyz)
        q0 = np.asarray(self.field.equilibrium_values)
        g = np.zeros(len(q)); h = np.zeros(len(q)); s = 0.
        for i, primitive in enumerate(self.primitives):
            scale = self.scales[i]; delta = q[i]-q0[i]
            if primitive.kind == 'bond':
                if q[i] <= 0:
                    raise FloatingPointError('zero bond in native completion chart')
                value = q0[i]**2*(1/q0[i]-1/q[i])/scale
                first = q0[i]**2/q[i]**2/scale
                second = -2*q0[i]**2/q[i]**3/scale
            elif primitive.kind == 'angle':
                if abs(np.sin(q0[i])) < 1e-6:
                    raise ValueError('linear angle needs a nonsingular native chart')
                value = (np.cos(q0[i])-np.cos(q[i]))/np.sin(q0[i])/scale
                first = np.sin(q[i])/np.sin(q0[i])/scale
                second = np.cos(q[i])/np.sin(q0[i])/scale
            elif primitive.kind in ('dihedral', 'out_of_plane'):
                # Unlike sin(delta)**2 this has no false zero at pi.
                s += 4*np.sin(delta/2)**2/scale**2
                g[i] = 2*np.sin(delta)/scale**2
                h[i] = 2*np.cos(delta)/scale**2
                continue
            else:
                raise ValueError('unsupported native completion coordinate')
            s += value*value
            g[i] = 2*value*first
            h[i] = 2*(first*first+value*second)
        a = s/self.radius**2
        # Underflow is handled before evaluating large powers or fitted terms.
        if a > 700**(1/3):
            return 0., np.zeros(np.size(xyz)), np.zeros((np.size(xyz),)*2) if derivatives==2 else None
        w = float(np.exp(-a**3))
        if not derivatives:
            return w, None, None
        first = -3*a*a/self.radius**2*w
        b = primitive_b_matrix(self.primitives, xyz)
        gx = b.T@g
        gradient = first*gx*BOHR_TO_ANGSTROM
        if derivatives != 2:
            return w, gradient, None
        from types import SimpleNamespace
        from matrix_zaff.basic_primitive_derivative import analytic_basic_primitive_second_derivative
        hx = b.T@(h[:,None]*b)
        for i, primitive in enumerate(self.primitives):
            item = SimpleNamespace(function={'bond':'R','angle':'A','dihedral':'D','out_of_plane':'U'}[primitive.kind],
                                   atoms=tuple(j+1 for j in primitive.atoms))
            for j,k,value in analytic_basic_primitive_second_derivative(item,xyz).entries:
                hx[j,k] += g[i]*value
        second = (9*a**4-6*a)/self.radius**4*w
        hessian = (first*hx+second*np.outer(gx,gx))*BOHR_TO_ANGSTROM**2
        return w, gradient, hessian

    def energy_gradient(self, xyz):
        return self.energy_gradient_vectorized(xyz)

    def energy_gradient_vectorized(self, xyz):
        xyz = np.asarray(xyz,float)
        w, gradient_w, _ = self._switch(xyz,derivatives=1)
        eb,gb = self.baseline.energy_gradient_vectorized(xyz)
        if w == 0:
            return eb,gb
        delta_energy,delta_gradient = self.delta.energy_gradient_vectorized(xyz,native_products_only=True)
        return float(eb+w*delta_energy), gb+w*delta_gradient+delta_energy*gradient_w

    def __call__(self, xyz):
        xyz = np.asarray(xyz,float)
        w,gradient_w,hessian_w = self._switch(xyz,derivatives=2)
        base = self.baseline(xyz)
        if w == 0:
            return base
        fitted = self.fitted(xyz)
        de = fitted.energy_hartree-base.energy_hartree
        dg = fitted.gradient_hartree_per_bohr-base.gradient_hartree_per_bohr
        h = (base.hessian_hartree_per_bohr2+w*(fitted.hessian_hartree_per_bohr2-base.hessian_hartree_per_bohr2)
             +np.outer(gradient_w,dg)+np.outer(dg,gradient_w)+de*hessian_w)
        return NativePicPoint(float(base.energy_hartree+w*de),
            base.gradient_hartree_per_bohr+w*dg+de*gradient_w,(h+h.T)/2)

    def energies(self, geometries, *, batch_size=64):
        xyz = np.asarray(geometries,float)
        if xyz.ndim != 3 or xyz.shape[1:] != (len(self.atoms),3) or not np.all(np.isfinite(xyz)):
            raise ValueError('finite native geometry batch required')
        weights = np.array([self._switch(x)[0] for x in xyz])
        baseline = self.baseline.energies(xyz,batch_size=batch_size)
        active = weights > 0
        result = baseline.copy()
        if np.any(active):
            fitted = self.fitted.energies(xyz[active],batch_size=batch_size)
            result[active] += weights[active]*(fitted-baseline[active])
        return result

    def energy(self, xyz):
        return float(self.energies(np.asarray(xyz)[None])[0])


def run_native_coupling_completion(request_path):
    """Native four-jet -> protected completion -> finite multistart audit.

    Request paths, radii, native scales and search domain are explicit. No
    electronic observation is acquired or used to change the frozen fit.
    A successful finite search is not a spectral or global-PES certificate.
    """
    import json, resource, socket, time, hashlib
    from pathlib import Path
    from threadpoolctl import threadpool_limits
    from .native_pic_field import load_native_pic_field, save_native_pic_field
    from .native_local_completion import audit_native_minima
    path = Path(request_path).resolve()
    request = json.loads(path.read_text())
    required = {'schema','required_host','memory_gib','fitted_field','baseline_field',
                'minima_search','factor_scales','radii','output_directory'}
    optional = {'workers','search_options','preserve_nonnegative_terms'}
    if (request.get('schema') != 'matrix.architect.native_coupling_completion_request.v1'
            or not required <= request.keys() or request.keys()-required-optional
            or request['required_host'].split('.')[0] != socket.gethostname().split('.')[0]
            or request['memory_gib'] != 128):
        raise ValueError('complete native completion request, matching remote host and 128 GiB required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    resolve = lambda name: (path.parent/request[name]).resolve()
    output = resolve('output_directory'); output.mkdir(parents=True,exist_ok=False)
    fitted_path,baseline_path = resolve('fitted_field'),resolve('baseline_field')
    fitted_data = json.loads(fitted_path.read_text()); baseline_data = json.loads(baseline_path.read_text())
    for key in ('schema','primitives','field','nonbonded','energy_offset_hartree'):
        if fitted_data[key] != baseline_data[key]:
            raise ValueError('completion must preserve the identical frozen native parent')
    fitted = load_native_pic_field(fitted_path); baseline = load_native_pic_field(baseline_path)
    count = len(baseline.corrections)
    if fitted.corrections[:count] != baseline.corrections:
        raise ValueError('fitted field does not contain the frozen parent corrections')
    radii = tuple(float(r) for r in request['radii'])
    if not radii or any(not np.isfinite(r) or r<=0 for r in radii) or list(radii)!=sorted(set(radii),reverse=True):
        raise ValueError('explicit decreasing positive completion radii required')
    with np.load(resolve('minima_search'),allow_pickle=False) as search:
        reference = search['reference_angstrom']
        arrays = {key:search[key] for key in ('search_basis_angstrom','seeds','bounds','allowed_minima')}
        counterexamples = list(search['counterexamples_angstrom']) if 'counterexamples_angstrom' in search else []
    options = dict(request.get('search_options',{}))
    if options.keys()-{'gradient_tolerance','curvature_tolerance','basin_tolerance','maximum_iterations','refinement_iterations'}:
        raise ValueError('unknown native minima search option')
    started = time.monotonic(); history = []; chosen = None
    with threadpool_limits(limits=request.get('workers',4)):
        for index,radius in enumerate(radii):
            candidate = NativeCouplingCompletedField(fitted,baseline_correction_count=count,
                factor_scales=request['factor_scales'],radius=radius,
                preserve_nonnegative_terms=request.get('preserve_nonnegative_terms',True))
            reference_energy = candidate.energy_gradient_vectorized(reference)[0]
            energies = [float(candidate.energy_gradient_vectorized(x)[0]-reference_energy) for x in counterexamples]
            row = dict(radius=radius,previous_counterexample_energies_hartree=energies)
            save_native_pic_field(output/f'candidate-{index}.json',candidate)
            print('native coupling completion',radius,'counterexample minimum',min(energies,default=None),flush=True)
            if any(e < -1e-8 for e in energies):
                row['rejected'] = 'NEGATIVE_COUNTEREXAMPLE'; history.append(row); continue
            audit = audit_native_minima(candidate,reference,**arrays,**options,stop_on_failure=True)
            row['audit'] = audit; history.append(row)
            (output/'progress.json').write_text(json.dumps(history,indent=2)+'\n')
            if audit['search_passed']:
                chosen = candidate
                save_native_pic_field(output/'minima-screened-native.json',candidate)
                break
            for point in audit['points']:
                if point['candidate_unphysical_descent'] or point['candidate_spurious_minimum']:
                    counterexamples.append(reference+(np.asarray(point['search_coordinates'])@arrays['search_basis_angstrom']).reshape(reference.shape))
            if not audit['candidate_unphysical_descents'] and not audit['candidate_spurious_minima']:
                break  # A numerical failure is not evidence for stronger physical damping.
    report = dict(schema='matrix.architect.native_coupling_completion_result.v1',
        minima_screen_passed=chosen is not None,history=history,
        accepted=False,physical_field_qualified=False,spectral_accuracy_assessed=False,
        reference_derivatives_preserved_through_order=4,leading_added_energy_order=9,
        local_quartic_refitted=False,external_electronic_points_used=0,
        baseline_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        fitted_sha256=hashlib.sha256(fitted_path.read_bytes()).hexdigest(),
        source_local_fit=fitted.metadata.get('local_source_reconstruction',{}),
        execution_host=socket.gethostname(),memory_gib=128,elapsed_seconds=time.monotonic()-started,
        global_absence_of_other_minima_proved=False)
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
