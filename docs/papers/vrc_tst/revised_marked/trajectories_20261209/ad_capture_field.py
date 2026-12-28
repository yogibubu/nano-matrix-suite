"""Differentiate the frozen scalar capture field without finite force steps.

The original resident value functions are rebound to a float64 Torch array
backend. Bernstein scan curves and directional contacts have exact value
adapters. Coefficients and the field's potential identity stay unchanged.
"""
import hashlib
import inspect
import math
import textwrap
import warnings
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
import numpy as np
import torch
from scipy.constants import physical_constants

BOHR = physical_constants['Bohr radius'][0]*1.e10


class TorchArrays:
    pi = np.pi
    @staticmethod
    def asarray(x, dtype=None):
        if isinstance(x, torch.Tensor):
            target = torch.float64 if dtype is float else torch.int64 if dtype is int else None
            return x.to(dtype=target) if target is not None else x
        a = np.asarray(x, dtype=dtype)
        target = torch.bool if a.dtype.kind == 'b' else torch.int64 if a.dtype.kind in 'iu' else torch.float64
        return torch.as_tensor(a.copy(), dtype=target)
    @classmethod
    def binary(cls, function, x, y): return function(cls.asarray(x), cls.asarray(y))
    @classmethod
    def sqrt(cls, x): return torch.sqrt(torch.clamp(cls.asarray(x), min=1e-40))
    @classmethod
    def maximum(cls, x, y): return cls.binary(torch.maximum, x, y)
    @classmethod
    def minimum(cls, x, y): return cls.binary(torch.minimum, x, y)
    @classmethod
    def logaddexp(cls, x, y): return cls.binary(torch.logaddexp, x, y)
    @classmethod
    def divide(cls, x, y, out=None, where=None):
        x,y = cls.asarray(x),cls.asarray(y)
        if where is None: return x/y
        where = cls.asarray(where)
        safe = torch.where(where, y, torch.ones_like(y))
        value = x/safe
        return torch.where(where, value, torch.zeros_like(value) if out is None else out)
    @staticmethod
    def eye(n): return torch.eye(n, dtype=torch.float64)
    @staticmethod
    def ones(shape): return torch.ones(shape, dtype=torch.float64)
    @staticmethod
    def zeros(shape): return torch.zeros(shape, dtype=torch.float64)
    @staticmethod
    def empty(shape): return torch.empty(shape, dtype=torch.float64)
    @staticmethod
    def full(shape, value): return torch.full(shape, value, dtype=torch.float64)
    @staticmethod
    def clip(x, low, high): return torch.clamp(x, low, high)
    @staticmethod
    def flatnonzero(x): return torch.nonzero(x, as_tuple=False).reshape(-1)
    @staticmethod
    def stack(items, axis=0): return torch.stack(list(items), dim=axis)
    @staticmethod
    def concatenate(items, axis=0): return torch.cat(tuple(items), dim=axis)
    @staticmethod
    def cross(x, y): return torch.linalg.cross(x, y, dim=-1)
    @staticmethod
    def einsum(pattern, *items): return torch.einsum(pattern, *(TorchArrays.asarray(v) for v in items))
    @staticmethod
    def sum(x, axis=None): return torch.sum(x, dim=axis)
    @staticmethod
    def min(x, axis=None): return torch.amin(x, dim=axis)
    @staticmethod
    def mean(x, axis=None): return torch.mean(x, dim=axis)
    @staticmethod
    def prod(x, axis=None): return torch.prod(x, dim=axis)
    @staticmethod
    def all(x, axis=None): return torch.all(x, dim=axis)
    @staticmethod
    def any(x, axis=None): return torch.any(x, dim=axis)
    arange = staticmethod(torch.arange)
    exp = staticmethod(torch.exp)
    expm1 = staticmethod(torch.expm1)
    tanh = staticmethod(torch.tanh)
    zeros_like = staticmethod(torch.zeros_like)
    isfinite = staticmethod(lambda x: torch.isfinite(TorchArrays.asarray(x)))
    broadcast_to = staticmethod(torch.broadcast_to)
    swapaxes = staticmethod(torch.swapaxes)
    cos = staticmethod(lambda x: torch.cos(TorchArrays.asarray(x)))
    sin = staticmethod(lambda x: torch.sin(TorchArrays.asarray(x)))
    linalg = SimpleNamespace(norm=lambda x, axis=None, keepdims=False:
        torch.linalg.vector_norm(x, dim=axis, keepdim=keepdims), solve=torch.linalg.solve)


T = TorchArrays

def unit(x): return x/torch.linalg.vector_norm(x, dim=-1, keepdim=True)


class CallableOwner:
    def __call__(self, *args, **kwargs): return self._call(*args, **kwargs)


class BernsteinCurve:
    def __init__(self, curve):
        self.knots = T.asarray(curve.x)
        self.coefficients = T.asarray(curve.c)
    def __call__(self, x):
        i = torch.bucketize(x.detach(), self.knots[1:-1], right=True)
        t = (x-self.knots[i])/(self.knots[i+1]-self.knots[i])
        values = self.coefficients[:,i]
        shape = (1, -1)+tuple(1 for _ in range(values.ndim-2))
        t = t.reshape(shape)
        while values.shape[0] > 1:
            values = (1-t)*values[:-1]+t*values[1:]
        return values[0]


class ScanResponse:
    def __init__(self, response):
        self.interval = response.interval
        self.coordinate = response.coordinate
        self.energy = BernsteinCurve(response.energy_curve)
        self.angular = BernsteinCurve(response.angular_curve)
    def energy_values(self, radii, coordinates):
        x = radii if self.coordinate == 'R' else 1/radii
        return self.energy(x)+(self.angular(x)*coordinates).sum(-1)


class DirectionalContacts:
    def __init__(self, original): self.interactions = original.interactions
    def energies(self, candidates, environment, *, radial_evaluation):
        if radial_evaluation != 'analytic': raise ValueError('analytic contact form required')
        result = torch.zeros(len(candidates), dtype=torch.float64)
        for item in self.interactions:
            def point(side, i):
                return candidates[:,i] if side == 'candidate' else torch.broadcast_to(environment[i], (len(candidates),3))
            anchor = point(item.anchor_side, item.anchor_index)
            contact = point(item.contact_side, item.contact_index)
            terminal = point(item.terminal_side, item.terminal_index)
            first, second = anchor-contact, terminal-contact
            r = torch.linalg.vector_norm(second, dim=-1)
            cosine = (first*second).sum(-1)/(torch.linalg.vector_norm(first, dim=-1)*r)
            angular = torch.clamp(-torch.clamp(cosine, -1., 1.), min=0.)**item.angular_power
            z = r/item.radial_scale_angstrom; alpha = item.alpha
            radial = item.epsilon_kcal_per_mol*(torch.exp(alpha*(1-z))-(z**4-2*z**2+3)*torch.exp(.5*alpha*(1-z)))
            if item.kind == 'hydrogen_bond':
                t = torch.clamp((r-item.switch_on_angstrom)/(item.switch_off_angstrom-item.switch_on_angstrom), 0., 1.)
                radial *= 1-10*t**3+15*t**4-6*t**5
            modulation = math.exp(max(-4., min(4., item.charge_beta*item.charge_product+item.synthon_beta*item.synthon_score)))
            result = result+radial*angular*modulation
        return result


def differentiable_owner(original):
    """Rebind only supplied numerical value functions; never execute constructors."""
    globals_cache = {}
    function_cache = {}
    helper_names = ('capture_descriptors', 'contact_pose_descriptors', 'mapped_sites',
                    'gaussian_charge_flow_components', 'inner_residual_window', '_positive_flat_window')
    def clone(function):
        if function in function_cache: return function_cache[function]
        key = id(function.__globals__)
        if key not in globals_cache:
            namespace = dict(function.__globals__)
            namespace.update(np=T, erf=torch.erf, _unit=unit)
            globals_cache[key] = namespace
            for name in helper_names:
                value = function.__globals__.get(name)
                if inspect.isfunction(value): namespace[name] = clone(value)
        namespace = globals_cache[key]
        result = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
        defaults = dict(function.__kwdefaults__ or {})
        for key in defaults:
            if key == 'unit': defaults[key] = unit
            elif key == 'stack': defaults[key] = T.stack
            elif key == 'cross': defaults[key] = T.cross
        result.__kwdefaults__ = defaults
        function_cache[function] = result
        return result
    def bind(owner, methods):
        result = CallableOwner(); result.__dict__.update(owner.__dict__)
        for name, value in tuple(result.__dict__.items()):
            if isinstance(value, np.ndarray): setattr(result, name, T.asarray(value))
        if 'groups' in result.__dict__:
            result.groups = [tuple(T.asarray(v) for v in group) for group in result.groups]
        for name in methods:
            function = clone(getattr(type(owner), name))
            setattr(result, '_call' if name == '__call__' else name, MethodType(function, result))
        return result
    def gap(owner): return bind(owner, ('basis_values', 'energy_values'))
    def prior(owner): return bind(owner, ('values', 'smooth_values'))
    parent = bind(original.parent, ('_frame', '_mirror', '_coordinates', '_common', '_polarization', '_residual', '__call__'))
    parent.hb = [(coefficient, DirectionalContacts(owner)) for coefficient, owner in original.parent.hb]
    if parent.completion is not None:
        parent.completion = gap(original.parent.completion)
        parent.shape_prior = prior(original.parent.shape_prior)
    result = bind(original, ('_coordinates', '__call__'))
    result.parent = parent
    result.patches = [(record, ScanResponse(electronic), ScanResponse(restricted), T.asarray(center), T.asarray(projection))
                      for record,electronic,restricted,center,projection in original.patches]
    if original.completion is not None:
        result.completion = gap(original.completion); result.prior = prior(original.prior)
    return result


class AutogradCaptureForces:
    def __init__(self, field):
        torch.set_num_threads(1)
        self.owner = differentiable_owner(field)
        self.potential_id = field.potential_id
        self.implementation_id = hashlib.sha256((Path(__file__).read_text()+torch.__version__).encode()).hexdigest()
        self.single_geometry_owner = None
    def compile_single_geometry(self, reference_angstrom):
        """Trace the resident expression at fixed batch size one.

        Evaluate every scan with its radius bounded by its original support.
        The resident compact radial window is exactly zero outside that support.
        This keeps inactive scans in the graph and avoids a traced Python branch.
        All coefficients and numerical value expressions are retained.
        """
        function = self.owner._call.__func__
        source = textwrap.dedent(inspect.getsource(function))
        before = 'active=(radius>low)&(radius<high)'
        radii = 'rr=radius[ids]'
        if source.count(before) != 1 or source.count(radii) != 1:
            raise ValueError('unsupported resident scan expression for fixed-batch tracing')
        source = source.replace(before, 'active=np.isfinite(radius)').replace(
            radii, 'rr=np.clip(radius[ids],low,high)')
        namespace = dict(function.__globals__)
        exec(compile(source, '<resident-full-scan-expression>', 'exec'), namespace)
        owner = CallableOwner(); owner.__dict__.update(self.owner.__dict__)
        owner._call = MethodType(namespace['__call__'], owner)
        reference = T.asarray(np.asarray(reference_angstrom, float)[None])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', torch.jit.TracerWarning)
            self.single_geometry_owner = torch.jit.trace(
                lambda x: owner(x), reference, check_trace=False)
        self.implementation_id = hashlib.sha256((self.implementation_id+';torch-jit-batch-one').encode()).hexdigest()
    def values(self, xyz_angstrom):
        with torch.no_grad(): return self.owner(T.asarray(xyz_angstrom)).detach().numpy()
    def cartesian_energy_gradient(self, xyz_angstrom):
        x = T.asarray(np.asarray(xyz_angstrom, float)).requires_grad_(True)
        owner = self.owner if self.single_geometry_owner is None else self.single_geometry_owner
        energy = owner(x[None])
        gradient, = torch.autograd.grad(energy.sum(), x)
        if not bool(torch.isfinite(gradient).all()): raise FloatingPointError('nonfinite automatic capture gradient')
        return float(energy[0].detach()), gradient.detach().numpy()*BOHR
    def energy_gradient(self, xyz_bohr):
        from matrix_mifune.cartesian import AnalyticEvaluation
        energy, gradient = self.cartesian_energy_gradient(np.asarray(xyz_bohr, float)*BOHR)
        return AnalyticEvaluation(energy, gradient)
