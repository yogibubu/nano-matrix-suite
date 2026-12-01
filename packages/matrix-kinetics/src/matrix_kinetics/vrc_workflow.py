"""VRC integration with the existing ARCHITECT, SENTINEL and MIFUNE owners."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


@dataclass
class ZaffInteraction:
    """Energy-only ZAFF batches with a declared separated-fragment energy zero.

    The artifact must describe the complete two-fragment system, including
    interfragment terms. A local single-minimum harmonic artifact is not a
    capture surface merely because it can be evaluated.
    """
    force_field: object
    separated_energy_hartree: float
    potential_id: str
    energy_zero_provenance: str

    @classmethod
    def from_artifact(cls, path, *, separated_energy_hartree, energy_zero_provenance):
        from matrix_architect.model import load_force_field
        path = Path(path)
        if not np.isfinite(separated_energy_hartree) or not energy_zero_provenance:
            raise ValueError('finite separated-fragment energy and provenance required')
        identity = sha256(path.read_bytes() + json.dumps(
            [separated_energy_hartree, energy_zero_provenance]).encode()).hexdigest()
        return cls(load_force_field(path), float(separated_energy_hartree), identity,
                   energy_zero_provenance)

    def __call__(self, geometries_angstrom):
        from matrix_architect.model import evaluate_force_field_batch
        values = evaluate_force_field_batch(self.force_field, geometries_angstrom,
                                           properties=('energy',), device='cpu')
        return np.array([p.energy_hartree for p in values])-self.separated_energy_hartree

    def cartesian_energy_gradient(self, coordinates_angstrom):
        """Analytic ZAFF gradient in Hartree/bohr at Angstrom coordinates."""
        from matrix_architect.model import evaluate_force_field
        point = evaluate_force_field(self.force_field, coordinates_angstrom,
                                     properties=('energy', 'gradient'))
        return point.energy_hartree-self.separated_energy_hartree, point.gradient_hartree_per_bohr

    def cartesian_jet(self, coordinates_angstrom):
        """Analytic ZAFF energy, gradient and Hessian in atomic units."""
        from matrix_architect.model import evaluate_force_field
        point = evaluate_force_field(self.force_field, coordinates_angstrom,
                                     properties=('energy', 'gradient', 'hessian'))
        return (point.energy_hartree-self.separated_energy_hartree,
                point.gradient_hartree_per_bohr, np.asarray(point.hessian_hartree_per_bohr2))

    def energy_gradient(self, coordinates_bohr):
        """MIFUNE evaluator: unit conversion only; analytic gradient stays owned by ZAFF."""
        from scipy.constants import physical_constants
        from matrix_mifune.cartesian import AnalyticEvaluation
        bohr_A = physical_constants['Bohr radius'][0]*1.e10
        energy, gradient = self.cartesian_energy_gradient(np.asarray(coordinates_bohr)*bohr_A)
        return AnalyticEvaluation(energy, np.asarray(gradient).reshape(np.shape(coordinates_bohr)))


@dataclass
class RadiallyCorrectedInteraction:
    """One Cartesian interaction plus a once-applied acquired radial residual.

    The atomic contact comes from the frozen coordinate owner. Its radius is
    a single-valued geometric function, shared by every contact facet. The
    residual supplies E/E'/E'' in cm-1 and Angstrom units, as ARCHITECT does.
    """
    interaction: object
    correction: object
    contact_atoms_zero_based: tuple[int, int]
    reference_id: str

    def __post_init__(self):
        a, b = self.contact_atoms_zero_based
        if (a == b or min(a, b) < 0 or not self.reference_id
                or not getattr(self.interaction, 'potential_id', '')
                or not callable(getattr(self.correction, 'jets', None))):
            raise ValueError('existing potential, radial jets, unique contact and reference identity required')

    @property
    def potential_id(self):
        return sha256(json.dumps([self.interaction.potential_id, self.reference_id,
                                  self.contact_atoms_zero_based]).encode()).hexdigest()

    def __call__(self, geometries_angstrom):
        xyz = np.asarray(geometries_angstrom, float)
        if xyz.ndim != 3 or xyz.shape[-1] != 3 or not np.all(np.isfinite(xyz)):
            raise ValueError('finite Cartesian geometry batch required')
        a, b = self.contact_atoms_zero_based
        radii = np.linalg.norm(xyz[:, a]-xyz[:, b], axis=1)
        radial = (self.correction.batch_jets(radii,np.ones((len(radii),1)))[:,0]
            if hasattr(self.correction,'batch_jets') else
            np.array([self.correction.jets(r,np.ones(1))[0]for r in radii]))/219474.6313705
        return self.interaction(xyz)+radial

    def cartesian_jet(self, geometry_angstrom):
        xyz = np.asarray(geometry_angstrom, float)
        energy, gradient, hessian = self.interaction.cartesian_jet(xyz)
        a, b = self.contact_atoms_zero_based
        delta = xyz[a]-xyz[b]; radius = np.linalg.norm(delta)
        if radius <= 0:
            raise ValueError('distinct radial contact atoms required')
        unit = delta/radius
        e, first, second = self.correction.jets(radius, np.ones(1))/219474.6313705
        gradient = np.array(gradient).reshape(xyz.shape).copy(); hessian = np.array(hessian).copy()
        gradient[a] += .529177210903*first*unit; gradient[b] -= .529177210903*first*unit
        block = .529177210903**2*((second-first/radius)*np.outer(unit, unit)+first/radius*np.eye(3))
        ia, ib = slice(3*a, 3*a+3), slice(3*b, 3*b+3)
        hessian[ia, ia] += block; hessian[ib, ib] += block
        hessian[ia, ib] -= block; hessian[ib, ia] -= block
        return float(energy+e), gradient.ravel(), (hessian+hessian.T)/2

    def energy_gradient(self, coordinates_angstrom):
        """LINK convention: Angstrom geometry; Hartree/bohr gradient."""
        energy, gradient, _ = self.cartesian_jet(coordinates_angstrom)
        return energy, gradient


def load_electronic_capture_interaction(path,*,diagnostic=False):
    """Load fitted components; unqualified potentials are blocked in production."""
    from matrix_zaff.fragment_dipole import FragmentDipoleInteraction
    from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower
    from matrix_zaff.interfragment_couplings import BoundedInterfragmentCouplings,InterfragmentSum
    from matrix_architect.capture_refit import interpolate_capture_radial_residual
    path=Path(path);record=json.loads(path.read_text())
    if record.get('schema')not in ('matrix.zaff.vrc-electronic-fit.v1','matrix.zaff.vrc-electronic-fit.v2'):
        raise ValueError('unsupported electronic capture potential')
    if not record['report']['qualified'] and not diagnostic:
        raise ValueError('electronic capture fit is unqualified; only explicit diagnostics are allowed')
    if record['schema']=='matrix.zaff.vrc-electronic-fit.v2':
        pair=InterfragmentInversePower.from_dict(record['pair'])
        if not pair.radial_shape_certificate()['passed']:
            raise ValueError('native radial shape constraints are not satisfied')
        if 'radial_correction'in record or 'coupling'in record:
            raise ValueError('unconstrained additive corrections do not preserve the native radial shape')
        return InterfragmentSum(FragmentDipoleInteraction.from_dict(record['dipole']),pair)
    if not diagnostic:
        raise ValueError('legacy free-coefficient capture fits lack native shape constraints; diagnostics only')
    prior=InterfragmentSum(FragmentDipoleInteraction.from_dict(record['dipole']),
        InterfragmentInversePower.from_dict(record['pair']),
        BoundedInterfragmentCouplings.from_dict(record['coupling']))
    radial=record['radial_correction']
    correction=interpolate_capture_radial_residual(radial['radii_angstrom'],radial['residual_hartree'],provenance=radial['source_id'])
    return RadiallyCorrectedInteraction(prior,correction,tuple(radial['contact_atoms_zero_based']),sha256(path.read_bytes()).hexdigest())


def fit_zaff_capture_residual(*args, **kwargs):
    """Delegate finite acquired E/G/H radial-jet residual fitting to ARCHITECT.

    Uses its independent excluded points, fit tolerances and retained prior
    asymptotes. Does not acquire QM data or change the existing ZAFF protocol.
    """
    from matrix_architect.capture_refit import fit_capture_refit
    return fit_capture_refit(*args, **kwargs)


def relax_analytic_soft_configuration(xyzin, *, potential, potential_id,
        active_coordinate_labels, run_directory, settings=None,
        initial_optimizer_hessian=None):
    """Relax declared internal ESALC-I while LINK holds all others fixed.

    The caller supplies the frozen ORACLE/SMITH description at this soft
    configuration. No pivot, molecular topology, active mode or kinetic
    metric is invented by the optimizer adapter. This computes an energy
    relaxation; transport of the induced metric is a separate operation.
    """
    from matrix_link.optimizer import coordinate_model_from_xyzin, optimize_geometry, OptimizerSettings
    from matrix_link.analytic_potential import AnalyticPotentialGeometryService
    labels = tuple(active_coordinate_labels)
    if not labels:
        raise ValueError('explicit nonempty internal coordinate selection required')
    model = coordinate_model_from_xyzin(xyzin, kind='sonic', coordinates=labels)
    settings = settings or OptimizerSettings(compute_final_hessian=False)
    if not settings.freeze_inactive_sonic or settings.stationary_point != 'minimum':
        raise ValueError('soft-configuration relaxation holds inactive ESALC-I fixed and minimizes active ones')
    service = AnalyticPotentialGeometryService(potential=potential, potential_id=potential_id,
        xyzin_path=xyzin, run_dir=run_directory, coordinate_model=model, settings=settings)
    return optimize_geometry(xyzin, run_dir=run_directory, coordinate_model=model,
        settings=settings, evaluation_service=service, initial_hessian=initial_optimizer_hessian,
        allow_native_sycart=False)


def reference_corrected_vrc_energies(low_level_hartree, low_reference_hartree,
        high_relaxed_reference_hartree, *, common_energy_origin,
        relaxation_hartree=None, reference_relaxation_hartree=None):
    """Attach the relaxed high-level 1D reference to the angular low-level PES.

    All energies use the declared separated-fragment origin and same radial
    coordinate. Relaxation arrays are ZAFF relaxed-minus-frozen differences,
    with the separated-fragment relaxation subtracted once. Since the high
    reference is already relaxed, its reference-path ZAFF correction must be
    subtracted: V = V_LL - U_LL + U_HL + delta_Z - delta_Z_ref.

    The existing fit/minimization owners supply the arrays. This assembly
    launches no optimizer or QM and never treats a search histogram as a flux.
    """
    if not isinstance(common_energy_origin, str) or not common_energy_origin.strip():
        raise ValueError('declared common separated-fragment energy origin required')
    if (relaxation_hartree is None) != (reference_relaxation_hartree is None):
        raise ValueError('full and reference-path relaxation must be supplied together')
    values = [low_level_hartree, low_reference_hartree, high_relaxed_reference_hartree]
    if relaxation_hartree is not None:
        values += [relaxation_hartree, reference_relaxation_hartree]
    if any(np.iscomplexobj(v) or not np.asarray(v).size
           or not np.all(np.isfinite(v)) for v in values):
        raise ValueError('finite real interaction and relaxation energies required')
    try:
        arrays = np.broadcast_arrays(*[np.asarray(v, float) for v in values])
    except ValueError as error:
        raise ValueError('compatible radial/angular energy array shapes required') from error
    result = arrays[0] - arrays[1] + arrays[2]
    if relaxation_hartree is not None:
        result = result + arrays[3] - arrays[4]
    return result


def run_exploration(config, reference, coordinate_to_cartesian, interaction_energy, *,
                    cycles, checkpoint_path, potential_id, coordinate_id):
    """Run/restart existing SENTINEL GA or MC on the declared coordinates.

    The coordinate map is the existing LINK/SMITH geometry reconstruction, or a
    caller's rigid-fragment pose map. Results identify candidate access regions;
    they are deliberately NOT weighted samples of the VRC flux measure.
    ``cycles`` is a total horizon, so a restart never repeats finished cycles.
    """
    from matrix_core import atomic_json_write
    from matrix_sentinel.strategies import PointEvaluation, strategy_from_config
    kind = str(config.get('strategy', '')).lower().replace('_', '-')
    if (config.get('delayed_acceptance') or config.get('proposal', 'random-walk') != 'random-walk'
            or config.get('pareto_objectives')):
        raise ValueError('energy-only exploration uses ordinary GA or random-walk MC; advanced objectives use LINK-SENTINEL directly')
    if kind not in ('genetic', 'ga', 'monte-carlo', 'mc'):
        raise ValueError('VRC exploration requires existing SENTINEL GA or MC')
    if not isinstance(cycles, int) or cycles < 1 or not potential_id or not coordinate_id:
        raise ValueError('positive cycle horizon and potential/coordinate identities required')
    path = Path(checkpoint_path)
    identity = sha256(json.dumps(dict(config=config, reference=list(reference),
        potential_id=potential_id, coordinate_id=coordinate_id), sort_keys=True).encode()).hexdigest()
    strategy = strategy_from_config(config, reference)
    completed, records = 0, []
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['identity'] != identity:
            raise ValueError('exploration restart belongs to another model or configuration')
        strategy.load_state_dict(saved['state'])
        completed, records = saved['completed_cycles'], saved['records']
    for cycle in range(completed, cycles):
        proposals = strategy.propose()
        if not proposals:
            break
        geometries = np.array([coordinate_to_cartesian(p.values) for p in proposals])
        energies = np.asarray(interaction_energy(geometries), float)
        if energies.shape != (len(proposals),) or not np.all(np.isfinite(energies)):
            raise ValueError('invalid exploratory energy batch')
        strategy.update(tuple(PointEvaluation(p.point_id, float(e),
            active_variable_values=tuple(p.values)) for p,e in zip(proposals, energies)))
        records.extend(dict(point_id=p.point_id, values=list(p.values), energy_hartree=float(e))
                       for p,e in zip(proposals, energies))
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(path, dict(schema='matrix.vrc.exploration.v1', identity=identity,
            completed_cycles=cycle+1, state=strategy.state_dict(), records=records), allow_nan=False)
    return dict(owner='matrix_sentinel', strategy=kind, records=records,
                use='access-region exploration only; not a flux quadrature')


def run_dynamics_exploration(*, initial_state_path, output_path, config, evaluator,
                              checkpoint_path=None, resume=False):
    """Use the restartable MIFUNE workflow, including its resource/analytic-force checks.

    Trajectories explore accessibility. No transmission coefficient or canonical
    flux is inferred from an unconstrained trajectory automatically.
    """
    from matrix_mifune.workflow import run_configured_dynamics
    return run_configured_dynamics(initial_state_path=initial_state_path,
        output_path=output_path, config=config, evaluator=evaluator,
        checkpoint_path=checkpoint_path, resume=resume)


def check_rigid_motion_invariance(interaction_energy, geometries_angstrom, *, tolerance_hartree=1.e-10):
    """Reject coordinate-frame-dependent local models before capture integration."""
    from scipy.spatial.transform import Rotation
    xyz = np.asarray(geometries_angstrom, float)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or not len(xyz) or not np.all(np.isfinite(xyz)):
        raise ValueError('finite Cartesian geometry batch required')
    if not np.isfinite(tolerance_hartree) or tolerance_hartree <= 0:
        raise ValueError('positive invariance tolerance required')
    reference = np.asarray(interaction_energy(xyz), float)
    residual = 0.
    for vector, shift in (([.3,-.8,.7],[2.,-1.,3.]), ([-.9,.2,.4],[-3.,4.,1.])):
        rotated = xyz @ Rotation.from_rotvec(vector).as_matrix().T + shift
        values = np.asarray(interaction_energy(rotated), float)
        if reference.shape != (len(xyz),) or values.shape != reference.shape or not np.all(np.isfinite([reference,values])):
            raise ValueError('invalid invariant energy batch')
        residual = max(residual,float(np.max(abs(values-reference))))
    if residual > tolerance_hartree:
        raise ValueError(f'potential violates rigid-motion invariance: {residual:.6g} Hartree')
    return dict(maximum_residual_hartree=residual,tolerance_hartree=tolerance_hartree)


def run_link_pose_exploration(definition, config, interaction_energy, *, cycles,
                              checkpoint_path, potential_id, coordinate_id):
    """Use SMITH's frozen fragment coordinates and LINK's direct pose reconstruction."""
    from matrix_link.rigid_pose import RigidComplexModel
    model = RigidComplexModel.from_definition(definition)
    if set(model.coordinate_indices) != set(range(model.coordinate_count)):
        raise ValueError('direct VRC pose exploration requires a fully rigid coordinate contract')
    reference = model.sonic_values_from_poses(model.reference_poses())
    return run_exploration(config, reference, model.realize_sonic, interaction_energy,
        cycles=cycles, checkpoint_path=checkpoint_path, potential_id=potential_id,
        coordinate_id=coordinate_id)


class RigidWaterDimerInteraction:
    """Unconfined rigid-water capture using the existing ZAFF Gaussian pair owner.

    This is the explicit water recipe, not the transferable ZAFF0 library.
    ``degauss-reference`` retains its original O--O double exponential;
    ``exp-pe`` uses the archived Exp-PE translation. Both keep all nine
    intermolecular Gaussian charge pairs, no wall and no radial cutoff.
    """
    def __init__(self, radial_model='exp-pe'):
        from importlib.resources import files
        from matrix_zaff.rigid_water import rigid_water_model,degauss_double_exponential
        from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR,KCAL_PER_MOL_TO_HARTREE
        self.water = rigid_water_model()
        if radial_model not in ('exp-pe','degauss-reference'):
            raise ValueError('unknown rigid-water radial model')
        self.radial = self.water.oxygen_exppe if radial_model == 'exp-pe' else degauss_double_exponential()
        self.radial_model = radial_model
        self.angstrom_to_bohr = ANGSTROM_TO_BOHR
        self.energy_conversion = KCAL_PER_MOL_TO_HARTREE
        record = files('matrix_zaff').joinpath('data/degauss_3p_exppe.json').read_bytes()
        self.potential_id = sha256(record+radial_model.encode()+b':uncut-cross-only.v1').hexdigest()

    def __call__(self, geometries_angstrom):
        from matrix_zaff.nonbonded import gaussian_cross_interaction_energies
        xyz = np.asarray(geometries_angstrom, float)
        if xyz.ndim != 3 or xyz.shape[1:] != (6,3) or not np.all(np.isfinite(xyz)):
            raise ValueError('finite O,H,H,O,H,H rigid dimer batch required')
        reference = self.water.reference_geometry_bohr()/self.angstrom_to_bohr
        for i,j in ((0,1),(0,2),(1,2)):
            lengths = np.linalg.norm(xyz.reshape(-1,3,3)[:,i]-xyz.reshape(-1,3,3)[:,j],axis=1)
            if not np.allclose(lengths,np.linalg.norm(reference[i]-reference[j]),rtol=0,atol=2.e-7):
                raise ValueError('capture evaluator requires rigid water geometries')
        widths = np.array(self.water.gaussian_sigmas_angstrom)*self.angstrom_to_bohr
        electro = gaussian_cross_interaction_energies(xyz[:,:3]*self.angstrom_to_bohr,
            self.water.charges_e,widths,xyz[:,3:]*self.angstrom_to_bohr,self.water.charges_e,widths)
        radius = np.linalg.norm(xyz[:,0]-xyz[:,3],axis=1)
        return electro+self.radial.energies(radius)*self.energy_conversion
