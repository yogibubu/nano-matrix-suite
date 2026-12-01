"""Energy-only evaluation of frozen, mapped rigid-fragment capture fields.

All site maps, contact indices and coefficients are supplied by the field
construction. No chemical perception, electronic calculation or fitting occurs.
The same energy serves every contact domain; only the integration is disjoint.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import erf, softmax

from .partitioned_residual import PartitionedResidualFit

BOHR_ANGSTROM = .529177210903


def capture_implementation_identity():
    """Identify the evaluated owners as well as their numerical dependencies.

    A parameter record alone cannot distinguish two installed versions of a
    delegated interaction. Paths are excluded so identical installations on
    different hosts retain the same content identity.
    """
    import scipy
    import matrix_zaff
    import matrix_smith.fragment_response
    root = Path(__file__).parent
    files = {'matrix_architect/'+name:root/name for name in
             ('capture_batch.py','partitioned_residual.py','positive_completion.py','contact_scan.py')}
    files['matrix_smith/fragment_response.py']=Path(matrix_smith.fragment_response.__file__)
    zaff = Path(matrix_zaff.__file__).parent
    files.update({'matrix_zaff/'+p.relative_to(zaff).as_posix():p
                  for p in zaff.rglob('*.py')})
    content = {name:hashlib.sha256(path.read_bytes()).hexdigest()
               for name,path in files.items()}
    content.update(numpy_version=np.__version__,scipy_version=scipy.__version__)
    return hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()


def _unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norm < 1.e-12):
        raise ValueError('singular supplied local site frame')
    return v/norm


def inner_residual_window(distances, inner_radius, outer_radius, *, flat_order=4):
    """C4 compact inner correction; the preceding field stays fixed outside.

    Works with NumPy arrays or differentiable array backends. This window
    restricts an additive residual, not a clipping of the total energy.
    """
    if not 0 < inner_radius < outer_radius:
        raise ValueError('ordered positive residual support radii required')
    t=(distances-inner_radius)/(outer_radius-inner_radius)
    return _positive_flat_window(t,flat_order=flat_order)


def _positive_flat_window(t, *, flat_order=4):
    """Stable complementary beta windows with four or six flat endpoint derivatives.

    Positive factors avoid cancellation near the zero-support boundary. Only
    dimensionless window roundoff is bounded; potential energies are unchanged.
    """
    t=t.clip(0.,1.)
    if flat_order==4:
        return ((1-t)**5*(1+t*(5+t*(15+t*(35+70*t))))).clip(0.,1.)
    if flat_order==6:
        return ((1-t)**7*(1+t*(7+t*(28+t*(84+t*(210+t*(462+924*t))))))).clip(0.,1.)
    raise ValueError('supported flat endpoint orders are four and six')


def capture_descriptors(x, record, *, unit=_unit, stack=np.stack):
    """Shared value expression for bounded descriptors and their AD reference.

    Array arithmetic is backend neutral; the supplied unit and stack operations
    permit differentiation of the identical geometry expression with Torch.
    """
    origin, axis, plane, approach, tip = record['angular_frame_atoms']
    e1 = unit(x[:, axis]-x[:, origin])
    e2 = x[:, plane]-x[:, origin]
    e2 = unit(e2-e1*(e1*e2).sum(-1)[:, None])
    rv = unit(x[:, approach]-x[:, origin])
    uv = unit(x[:, tip]-x[:, approach])
    values = [(a*b).sum(-1) for a, b in
              ((rv,e1), (rv,e2), (uv,e1), (uv,e2), (rv,uv))]
    values += [3/(((x[:,a]-x[:,b])**2).sum(-1)+9)**.5
               for a,b in record['angular_distance_pairs']]
    ea, eb = record['envelope_pair']
    envelope = (9/(((x[:,ea]-x[:,eb])**2).sum(-1)+9))**3
    return stack(values, axis=-1), envelope


def contact_pose_descriptors(x, record, *, unit=_unit, stack=np.stack):
    """Relative orientations referred to each supplied attachment direction.

    Each block contains five bounded orientation invariants and one softened
    radial coordinate. Contacts and chemical axes are supplied by ORACLE and
    SMITH, not selected during fitting.
    """
    origin,axis,plane,approach,tip=record['angular_frame_atoms']
    e1=unit(x[:,axis]-x[:,origin]);e2=x[:,plane]-x[:,origin]
    e2=unit(e2-e1*(e1*e2).sum(-1)[:,None]);uv=unit(x[:,tip]-x[:,approach])
    values=[]
    for a,b in record['attachment_pairs']:
        delta=x[:,b]-x[:,a];rv=unit(delta)
        values.extend((u*v).sum(-1)for u,v in ((rv,e1),(rv,e2),(uv,e1),(uv,e2),(rv,uv)))
        values.append(3/((delta*delta).sum(-1)+9)**.5)
    return stack(values,axis=-1)


def mapped_sites(x, recipes, *, unit=_unit, stack=np.stack, cross=np.cross):
    """Evaluate existing atom, axis, bisector and transverse-ring site maps."""
    result = [x[:, i] for i in range(x.shape[1])]
    for recipe in recipes:
        kind = recipe['kind']
        origin = x[:, recipe['origin']]
        u = unit(x[:, recipe['axis']]-origin)
        if kind == 'axis':
            direction = recipe.get('sign', 1.)*u
        elif kind == 'bisector_normal':
            v = unit(x[:, recipe['plane']]-origin)
            direction = (recipe['bisector']*unit(u+v)
                         +recipe['normal']*unit(cross(u, v)))
        elif kind == 'transverse_ring':
            v = x[:, recipe['plane']]-origin
            v = unit(v-u*(v*u).sum(-1)[:, None])
            direction = np.cos(recipe['angle'])*v+np.sin(recipe['angle'])*cross(u, v)
        else:
            raise ValueError('unsupported mapped site recipe')
        result.append(origin+recipe['distance_angstrom']*direction)
    return stack(result, axis=1)


def gaussian_charge_flow_components(sites, record, *, operations=None):
    """Permanent energy, variational induction and relaxed site charges.

    Optional array operations differentiate this same scalar expression. Site
    maps and all charge-flow parameters remain supplied by their owners.
    """
    if operations is None:
        from types import SimpleNamespace
        operations = SimpleNamespace(asarray=np.asarray, eye=np.eye, sqrt=np.sqrt,
            erf=erf, einsum=np.einsum, solve=np.linalg.solve, swapaxes=np.swapaxes)
    op = operations
    q = op.asarray(record['reference_charges'])
    width = op.asarray(record['site_widths_bohr'])
    groups = np.asarray(record['site_fragments'])
    ns = len(q)
    delta = (sites[:, :, None]-sites[:, None, :])/BOHR_ANGSTROM
    distance = op.sqrt((delta*delta).sum(-1)+op.eye(ns))
    coulomb = op.erf(distance/op.sqrt(2*(width[:, None]**2+width[None, :]**2)))/distance
    # Set the analytic self limit without an in-place differentiable update.
    diagonal = op.eye(ns)
    coulomb = coulomb*(1-diagonal)+diagonal/(np.sqrt(np.pi)*width)
    k = coulomb*op.asarray(groups[:, None] != groups[None, :])
    channels = np.asarray(record['charge_channels'], int)
    incidence = np.zeros((ns, len(channels)))
    incidence[channels[:, 0], np.arange(len(channels))] = 1
    incidence[channels[:, 1], np.arange(len(channels))] = -1
    channel_distance = op.sqrt((delta[:, channels[:, 0], channels[:, 1]]**2).sum(-1))
    overlap = 1/(1+(channel_distance/op.asarray(record['channel_radii_bohr']))**6)
    b = op.asarray(incidence)[None]*overlap[:, None]
    drive = k@q+op.asarray(record['site_bias_hartree'])
    rhs = op.einsum('nsc,ns->nc', b, drive)
    hardness = op.eye(len(channels))*op.asarray(record['channel_hardness_hartree'])
    lhs = op.swapaxes(b, 1, 2)@coulomb@b+hardness
    flow = op.solve(lhs, rhs[:, :, None])[:, :, 0]
    permanent = .5*op.einsum('s,nst,t->n', q, k, q)
    induction = -.5*(rhs*flow).sum(-1)
    charges = q[None]-op.einsum('nsc,nc->ns', b, flow)
    return permanent, induction, charges


def _neural_values(record, z):
    """Value block of the existing reference-preserving neural owner."""
    if record['schema'] != 'matrix.neural-reference-residual.v1':
        raise ValueError('unsupported relative component model')
    state = {k:np.asarray(v) for k, v in record['state'].items()}
    values = []
    for p in state['permutations'].astype(int):
        hidden = np.tanh(((z[:, p]-state['center'])/state['scales'])
                         @state['network.0.weight'].T+state['network.0.bias'])
        values.append(hidden@state['network.2.weight'].T+state['network.2.bias'])
    return record['energy_scale_hartree']*np.mean(values, axis=0)


class FrozenCaptureInteraction:
    """Resident batched scalar PES, with an immutable complete model identity.

    The public input and output units are Angstrom and Hartree. This adapter
    computes no Cartesian gradients, Hessians or parameter derivatives. Its
    value parity must be established against the full fitted E/G evaluator
    before a production flux calculation.
    """
    def __init__(self, record):
        if record.get('schema') != 'matrix.architect.frozen_capture_energy.v1':
            raise ValueError('unsupported frozen capture model')
        self.record = json.loads(json.dumps(record))
        self.parameter_id = hashlib.sha256(json.dumps(self.record, sort_keys=True,
            separators=(',', ':')).encode()).hexdigest()
        self.implementation_id = capture_implementation_identity()
        self.potential_id = hashlib.sha256(json.dumps(dict(
            schema='matrix.architect.capture_implementation_identity.v1',
            parameters=self.parameter_id,implementation=self.implementation_id),
            sort_keys=True,separators=(',', ':')).encode()).hexdigest()
        self.residual = PartitionedResidualFit.from_dict(self.record['residual'])
        self.contact_scans = []
        self.gap_completions = []
        if self.record.get('protected_gap_completions'):
            from .positive_completion import ProtectedGapCompletion
            for block in self.record['protected_gap_completions']:
                support=block['radial_support']
                if support.get('kind','compact')=='envelope':
                    if not isinstance(support['power'],int) or support['power']<2:
                        raise ValueError('subleading positive completion must decay at least as R^-12')
                else:
                    inner_residual_window(np.array([support['inner_radius_angstrom']]),
                        support['inner_radius_angstrom'],support['outer_radius_angstrom'])
                for interval in support.get('reference_intervals',[]):
                    if (not isinstance(interval['group'],int) or not 0<=interval['group']<len(block['field']['groups'])
                            or not isinstance(interval['contact_index'],int)
                            or not 0<=interval['contact_index']<len(self.record['attachment_pairs'])):
                        raise ValueError('supplied reference block and contact indices required')
                    inner_residual_window(np.array([interval['full_protection_radius_angstrom']]),
                        interval['full_protection_radius_angstrom'],interval['zero_protection_radius_angstrom'])
                if block.get('response', 'constant') not in ('constant', 'localized-deficit'):
                    raise ValueError('unsupported positive completion response')
                if block.get('response') == 'localized-deficit':
                    width = block.get('deficit_width_hartree', 0.)
                    if not np.isfinite(width) or width <= 0 or not self.record.get('shape_reference'):
                        raise ValueError('localized completion requires a smooth retained-force reference')
                    support = dict(support, response='localized-deficit', deficit_width_hartree=width)
                self.gap_completions.append((ProtectedGapCompletion.from_dict(block['field']),support))
        self.contact_walls = []
        if self.record.get('protected_contact_walls'):
            from .positive_completion import ProtectedContactWall
            for block in self.record['protected_contact_walls']:
                k = block['contact_index']
                wall = ProtectedContactWall.from_dict(block['field'])
                if (not isinstance(k,int) or not 0 <= k < len(self.record['attachment_pairs'])
                        or wall.centers.shape[1] != 5):
                    raise ValueError('matching supplied contact index and pose coordinates required')
                self.contact_walls.append((k,wall))
        if self.record.get('contact_scan_patches'):
            from .contact_scan import ContactScanResponse
            native_record = dict(self.record)
            for key in ('contact_scan_patches', 'protected_contact_walls', 'protected_gap_completions', 'repulsive_completions', 'repulsive_completion',
                        'completion_provenance', 'added_residuals'):
                native_record.pop(key, None)
            native_record['relative_models'] = []
            native_record['residual'] = dict(native_record['residual'],
                observations=np.zeros_like(native_record['residual']['observations']).tolist())
            self.contact_native = FrozenCaptureInteraction(native_record)
            baselines={patch.get('baseline','native')for patch in self.record['contact_scan_patches']}
            if not baselines.issubset({'native','shell-parent'}):
                raise ValueError('unsupported contact response baseline')
            if 'shell-parent' in baselines:
                parent_record=dict(self.record)
                for key in ('contact_scan_patches','protected_gap_completions','protected_contact_walls'):
                    parent_record.pop(key,None)
                self.contact_shell_parent=FrozenCaptureInteraction(parent_record)
            for patch in self.record['contact_scan_patches']:
                contact = patch['contact_index']
                center, projection = map(np.asarray, (patch['orientation_center'], patch['projection']))
                if (not isinstance(contact,int) or not 0 <= contact < len(self.record['attachment_pairs'])
                        or center.shape != (5,) or projection.shape != (5,4)
                        or not np.all(np.isfinite(center)) or not np.all(np.isfinite(projection))
                        or not np.isfinite(patch['angular_support_radius'])
                        or patch['angular_support_radius'] <= 0):
                    raise ValueError('finite supplied contact patch coordinates and support required')
                self.contact_scans.append((patch, ContactScanResponse.from_dict(patch['response'])))
        self.added_residuals=[]
        for block in self.record.get('added_residuals',[]):
            support=block['radial_support']
            inner_residual_window(np.array([support['inner_radius_angstrom']]),
                support['inner_radius_angstrom'],support['outer_radius_angstrom'])
            self.added_residuals.append((PartitionedResidualFit.from_dict(block['field']),support,
                block.get('descriptors','shared')))
        self.completions = []
        blocks = self.record.get('repulsive_completions', [])
        if 'repulsive_completion' in self.record:
            if blocks:
                raise ValueError('declare one completion or an additive completion list')
            blocks = [self.record['repulsive_completion']]
        for block in blocks:
            from .positive_completion import CompactPositiveCompletion
            completion = CompactPositiveCompletion.from_dict(block['field'])
            indices = np.asarray(block['descriptor_indices'])
            power = block['envelope_power']
            if (indices.dtype.kind not in 'iu'
                    or indices.shape != (completion.centers.shape[1],)
                    or len(set(indices)) != len(indices)
                    or np.any(indices < 0)
                    or np.any(indices >= 5+len(self.record['angular_distance_pairs']))
                    or not isinstance(power,int) or power < 2):
                raise ValueError('compatible completion descriptors and a subleading radial envelope required')
            self.completions.append((completion,indices,power))
        self._hb = []
        from matrix_zaff.construction import DirectionalExpPEInteraction, ResolvedDirectionalExpPEContacts
        for term in self.record['hydrogen_bonds']:
            orbit = term['orbit']
            native = ResolvedDirectionalExpPEContacts(tuple(DirectionalExpPEInteraction(
                'hydrogen_bond', 'candidate', d, 'candidate', h, 'candidate', a,
                1./len(orbit), term['rmin_angstrom'], 12., term['power'])
                for d, h, a in orbit), 'saved mapped donor-H-acceptor orbit')
            self._hb.append((float(term['coefficient']), native))
        self._nn_reference = [_neural_values(v, np.zeros((1, len(v['state']['center']))))
                              for v in self.record['relative_models']]

    def __call__(self, geometries_angstrom, *, return_components=False):
        x = np.asarray(geometries_angstrom, float)
        if (x.ndim != 3 or x.shape[1:] != (self.record['atom_count'], 3)
                or not np.all(np.isfinite(x))):
            raise ValueError('finite batched Cartesian geometries required')
        if not len(x):
            return np.empty(0)
        r = self.record
        sites = mapped_sites(x, r['site_recipes'])
        permanent, induction, site_charges = gaussian_charge_flow_components(sites, r)
        energy = permanent+induction
        response_energy = energy.copy()

        z, envelope = capture_descriptors(x, r)
        angular = np.column_stack([np.prod(z[:, term], axis=1) for term in r['angular_monomials']])
        rep_factor = np.exp(3*np.tanh(angular@np.asarray(r['repulsion_angular_parameters'])/3))
        pairs = np.asarray(r['pair_atoms'], int)
        sq = np.sum((x[:, pairs[:, 0]]-x[:, pairs[:, 1]])**2, axis=-1)
        radius = np.sqrt(sq)
        groups = np.asarray(r['pair_groups'], int)
        rep = np.zeros(len(x))
        for exponent, coefficients in zip((2., 4.), np.asarray(r['repulsion_coefficients'])):
            # Saved native basis uses an orbit mean for each repulsive group.
            counts = np.bincount(groups)
            rep += np.sum(np.exp(-exponent*(radius-2))*coefficients[groups]/counts[groups], axis=1)
        rep *= rep_factor
        attraction = -np.sum(np.asarray(r['c6_coefficients'])[groups]/(sq+2.25)**3, axis=1)
        energy += rep+attraction
        hb_energy = np.zeros(len(x))
        for coefficient, native in self._hb:
            if coefficient:
                hb_energy += coefficient*native.energies(sites, np.zeros((1, 3)), radial_evaluation='analytic')
        energy += hb_energy
        contact = np.asarray(r['attachment_pairs'], int)
        scores = np.linalg.norm(x[:, contact[:, 0]]-x[:, contact[:, 1]], axis=-1)/r['contact_length_angstrom']
        weights = softmax(-scores/r['switch_width'], axis=1)
        descriptors = 9/(sq+9)
        components = np.column_stack((rep, attraction))
        relative_energy = np.zeros(len(x))
        for owner, model in enumerate(r['relative_models']):
            logvalue = envelope[:, None]*(_neural_values(model, descriptors)-self._nn_reference[owner])
            correction = np.sum(components*np.expm1(3*np.tanh(logvalue/3)), axis=1)
            relative_energy += weights[:, owner]*correction
        residual_energy = self.residual.energy_values(z, envelope[:, None]*weights)
        for field,support,descriptor_kind in self.added_residuals:
            gate=inner_residual_window(scores*r['contact_length_angstrom'],
                support['inner_radius_angstrom'],support['outer_radius_angstrom'])
            if descriptor_kind not in ('shared','contact-pose'):
                raise ValueError('unsupported additive-residual coordinate description')
            local_z=contact_pose_descriptors(x,r) if descriptor_kind=='contact-pose' else z
            residual_energy+=field.energy_values(local_z,envelope[:,None]*weights*gate)
        energy += relative_energy+residual_energy
        completion = np.zeros(len(x))
        for owner,indices,power in self.completions:
            completion += owner.energy_values(z[:,indices],envelope**power)
        energy += completion
        if self.contact_scans:
            pose = contact_pose_descriptors(x,r)
            native = self.contact_native(x)
            amplitudes, local_values = [], []
            for patch,response in self.contact_scans:
                k = patch['contact_index']
                radius = scores[:,k]*r['contact_length_angstrom']
                delta_pose = pose[:,6*k:6*k+5]-np.asarray(patch['orientation_center'])
                t = np.sum(delta_pose**2,axis=1)/patch['angular_support_radius']**2
                # The same C4 polynomial acts on squared angular distance;
                # it is regular at the center and flat at its boundary.
                angular = _positive_flat_window(t)
                radial = inner_residual_window(radius,
                    patch['inner_radius_angstrom'],patch['outer_radius_angstrom'])
                amplitude = angular*radial
                if np.any((amplitude>0)&(radius<response.interval[0]-1.e-10)):
                    raise ValueError('contact reconstruction requested below its acquired radial interval')
                qlocal = delta_pose@np.asarray(patch['projection'])
                value = response.energy_values(np.clip(radius,*response.interval),qlocal)
                amplitudes.append(amplitude)
                if patch.get('baseline','native')=='shell-parent':
                    from matrix_smith.fragment_response import fixed_contact_radius_geometries
                    local=native.copy()
                    active=amplitude>0
                    if np.any(active):
                        mapped=fixed_contact_radius_geometries(x[active],patch['moving_atoms'],
                            r['attachment_pairs'][k],response.interval[1])
                        local[active]=self.contact_shell_parent(mapped)
                    local_values.append(local+value)
                else:
                    local_values.append(native+value)
            amplitudes=np.array(amplitudes).T
            old_weight=np.prod(1-amplitudes,axis=1)
            denominator=old_weight+np.sum(amplitudes,axis=1)
            preceding_energy=energy
            energy=(old_weight*energy+np.sum(amplitudes*np.array(local_values).T,axis=1))/denominator
            contact_scan_correction=energy-preceding_energy
        if self.contact_walls:
            if not self.contact_scans:
                pose=contact_pose_descriptors(x,r)
            wall_energy=sum(wall.energy_values(pose[:,6*k:6*k+5],
                scores[:,k]*r['contact_length_angstrom'])for k,wall in self.contact_walls)
            energy+=wall_energy
        if self.gap_completions:
            if not self.contact_scans and not self.contact_walls:
                pose=contact_pose_descriptors(x,r)
            coordinates=np.column_stack([z]+[pose[:,6*k:6*k+5]for k in range(len(contact))])
            gap_energy=np.zeros(len(x))
            for field,support in self.gap_completions:
                if support.get('kind','compact')=='envelope':
                    amplitude=envelope**support['power']
                else:
                    gates=inner_residual_window(scores*r['contact_length_angstrom'],
                        support['inner_radius_angstrom'],support['outer_radius_angstrom'],flat_order=support.get('flat_order',4))
                    amplitude=1-np.prod(1-gates,axis=1)
                protection=np.ones((len(x),len(field.groups)))
                for block in support.get('reference_intervals',[]):
                    protection[:,block['group']]=inner_residual_window(
                        scores[:,block['contact_index']]*r['contact_length_angstrom'],
                        block['full_protection_radius_angstrom'],block['zero_protection_radius_angstrom'])
                correction = field.energy_values(coordinates, amplitude, protection)
                if support.get('response') == 'localized-deficit':
                    from .positive_completion import ForceCompatibleLowerEnvelope
                    width = support['deficit_width_hartree']
                    prior = ForceCompatibleLowerEnvelope.from_dict(r['shape_reference'])
                    lower = prior.smooth_values(z, width)
                    correction *= width * np.logaddexp(0., (lower-energy)/width)
                gap_energy += correction
            energy+=gap_energy
        if not np.all(np.isfinite(energy)):
            raise FloatingPointError('nonfinite frozen capture potential')
        if return_components:
            result = dict(energy=energy, gaussian_response=response_energy, repulsion=rep,
                dispersion=attraction, hydrogen_bond=hb_energy, relative=relative_energy,
                residual=residual_energy, site_charges=site_charges,
                residual_descriptors=z, residual_amplitudes=envelope[:, None]*weights)
            if self.completions:
                result['positive_repulsion_completion'] = completion
            if self.contact_scans:
                result['contact_scan_correction'] = contact_scan_correction
                result['preceding_field_weight'] = old_weight/denominator
            if self.contact_walls:
                result['protected_short_range_repulsion'] = wall_energy
            if self.gap_completions:
                result['protected_gap_repulsion'] = gap_energy
            return result
        return energy
