"""Normalized adaptive proposals and independent production integration.

Transport maps model a sampling density, never the potential-energy surface.
SAMC is used only during proposal preparation; rates retain an explicitly
normalized proposal and independent randomized-QMC production streams.
"""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
from scipy.stats import qmc


def _matrix(value, count):
    value = np.asarray(value, float)
    if value.ndim == 1:
        value = value[:, None]
    if value.ndim != 2 or len(value) != count or not np.all(np.isfinite(value)):
        raise ValueError('finite sample-by-observable values required')
    return value


@dataclass(frozen=True)
class HistogramTransport:
    """Finite autoregressive transport with a defensive uniform mixture."""
    probabilities: tuple
    bins: int
    depth: int
    uniform_fraction: float = .2

    @classmethod
    def fit(cls, points, weights, *, bins=8, depth=1, smoothing=.05,
            uniform_fraction=.2):
        x, w = np.asarray(points, float), np.asarray(weights, float)
        if (x.ndim != 2 or len(x) < 2 or w.shape != (len(x),)
                or np.any((x < 0) | (x >= 1)) or not np.all(np.isfinite(x))
                or not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0
                or type(bins) is not int or bins < 2 or depth not in (0, 1, 2)
                or not 0 < smoothing <= 1 or not 0 < uniform_fraction <= 1):
            raise ValueError('finite cube design, nonnegative weights and bounded transport required')
        digit = np.minimum((x*bins).astype(int), bins-1)
        tables = []
        for j in range(x.shape[1]):
            previous = min(j, depth)
            context = np.zeros(len(x), int)
            for k in range(j-previous, j):
                context = context*bins+digit[:, k]
            mass = np.bincount(context*bins+digit[:, j], weights=w,
                               minlength=bins**(previous+1)).reshape(-1, bins)
            total = mass.sum(1, keepdims=True)
            probability = np.divide(mass, total, out=np.full_like(mass, 1/bins), where=total>0)
            probability = (1-smoothing)*probability+smoothing/bins
            probability.setflags(write=False)
            tables.append(probability)
        return cls(tuple(tables), bins, depth, uniform_fraction)

    @property
    def dimension(self):
        return len(self.probabilities)

    @property
    def identity(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def to_dict(self):
        return dict(schema='matrix.adaptive.histogram_transport.v1', bins=self.bins,
                    depth=self.depth, uniform_fraction=self.uniform_fraction,
                    probabilities=[p.tolist() for p in self.probabilities])

    @classmethod
    def from_dict(cls, value):
        if value.get('schema') != 'matrix.adaptive.histogram_transport.v1':
            raise ValueError('unsupported transport')
        arrays = tuple(np.asarray(p, float) for p in value['probabilities'])
        bins, depth = value['bins'], value['depth']
        for j, p in enumerate(arrays):
            if (p.shape != (bins**min(j, depth), bins) or np.any(p <= 0)
                    or not np.all(np.isfinite(p)) or not np.allclose(p.sum(1), 1)):
                raise ValueError('normalized full-support conditional probabilities required')
        if not 0 < value['uniform_fraction'] <= 1:
            raise ValueError('defensive uniform fraction required')
        return cls(arrays, bins, depth, value['uniform_fraction'])

    def _context(self, x, j):
        context = np.zeros(len(x), int)
        for k in range(max(0, j-self.depth), j):
            context = context*self.bins+np.minimum((x[:, k]*self.bins).astype(int), self.bins-1)
        return context

    def transform(self, unit):
        u = np.asarray(unit, float)
        if u.ndim != 2 or u.shape[1] != self.dimension or np.any((u<0) | (u>=1)):
            raise ValueError('unit-cube coordinates required')
        x = np.empty_like(u)
        for j, table in enumerate(self.probabilities):
            probabilities = table[self._context(x, j)]
            cumulative = np.cumsum(probabilities, axis=1)
            digit = np.minimum((u[:, j, None]>=cumulative).sum(1), self.bins-1)
            lower = np.where(digit>0, cumulative[np.arange(len(x)), np.maximum(digit-1, 0)], 0.)
            x[:, j] = (digit+(u[:, j]-lower)/probabilities[np.arange(len(x)), digit])/self.bins
        return np.minimum(x, np.nextafter(1., 0.))

    def density(self, points):
        x = np.asarray(points, float)
        if x.ndim != 2 or x.shape[1] != self.dimension or np.any((x<0) | (x>=1)):
            raise ValueError('unit-cube coordinates required')
        result = np.ones(len(x))
        for j, table in enumerate(self.probabilities):
            digit = np.minimum((x[:, j]*self.bins).astype(int), self.bins-1)
            result *= self.bins*table[self._context(x, j), digit]
        return self.uniform_fraction+(1-self.uniform_fraction)*result

    def sample(self, seed, power):
        unit = qmc.Sobol(self.dimension+1, scramble=True, seed=seed).random_base2(power)
        transformed = self.transform(unit[:, 1:])
        uniform = unit[:, 0]<self.uniform_fraction
        transformed[uniform] = unit[uniform, 1:]
        return transformed, 1/self.density(transformed)


def samc_design(proxy, initial_points, *, steps=1024, bins=16, seed=0,
                local_scale=.12, global_fraction=.15):
    """Flat-histogram exploration for proposal training, not a rate estimator."""
    x = np.asarray(initial_points, float)
    if (x.ndim != 2 or len(x)<2 or steps<32 or bins<2
            or not 0<global_fraction<=1 or not 0<local_scale<1):
        raise ValueError('bounded flat-histogram design required')
    values = np.asarray(proxy(x), float)
    if values.shape != (len(x),) or not np.all(np.isfinite(values)):
        raise ValueError('finite scalar exploration proxy required')
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins+1)[1:-1]))
    edges = np.r_[-np.inf, edges, np.inf]
    count = len(edges)-1
    rng = np.random.default_rng(seed)
    position = x[0].copy()
    current = int(np.searchsorted(edges[1:-1], values[0], side='right'))
    log_density = np.zeros(count)
    visits = np.zeros(count, int)
    points = []
    accepted = 0
    for step in range(steps):
        proposal = rng.random(x.shape[1]) if rng.random()<global_fraction else np.mod(
            position+rng.normal(scale=local_scale, size=x.shape[1]), 1.)
        energy = float(np.asarray(proxy(proposal[None])).reshape(-1)[0])
        if not np.isfinite(energy):
            raise ValueError('nonfinite SAMC proxy')
        target = int(np.searchsorted(edges[1:-1], energy, side='right'))
        if np.log(rng.random()) < min(0., log_density[current]-log_density[target]):
            position, current = proposal, target
            accepted += 1
        gain = (32/(32+step))**.6
        log_density -= gain/count
        log_density[current] += gain
        visits[current] += 1
        if step >= steps//4:
            points.append(position.copy())
    return np.asarray(points), dict(method='SAMC proposal preparation only', visits=visits.tolist(),
        acceptance=accepted/steps, log_bin_density=log_density.tolist(),
        production_normalization='explicit frozen transport; no DOS-normalizer approximation')


def adaptive_integrate(function, dimension, *, method='transport', pilot_power=9,
                       production_power=11, replicates=8, seed=0, bins=8,
                       proxy=None, samc_steps=1024, uniform_fraction=.2):
    """Freeze a normalized proposal, then integrate on independent scrambles."""
    if (method not in ('rqmc', 'vegas', 'transport', 'samc_transport')
            or type(dimension) is not int or dimension<1 or replicates<2
            or not 1<=pilot_power<=24 or not 1<=production_power<=24 or seed<0):
        raise ValueError('supported integration method and finite budgets required')
    streams = np.random.SeedSequence(seed).spawn(replicates+2)
    stream = lambda i:int(streams[i].generate_state(1)[0])
    design = qmc.Sobol(dimension, scramble=True, seed=stream(0)).random_base2(pilot_power)
    pilot = _matrix(function(design), len(design))
    scale = np.maximum(np.mean(abs(pilot), axis=0), np.finfo(float).tiny)
    score = np.sqrt(np.mean((pilot/scale)**2, axis=1))
    exploration = None
    if method == 'samc_transport':
        if proxy is None:
            raise ValueError('SAMC requires an explicit physical exploration proxy')
        extra, exploration = samc_design(proxy, design, steps=samc_steps, seed=stream(1))
        values = _matrix(function(extra), len(extra))
        # Exploration is heuristic proposal preparation. A normalized density
        # and a fresh production sample prevent it from biasing the integral.
        design = np.vstack((design, extra))
        score = np.r_[score, np.sqrt(np.mean((values/scale)**2, axis=1))]
    transport = None if method=='rqmc' else HistogramTransport.fit(
        design, score, bins=bins, depth=0 if method=='vegas' else 1,
        uniform_fraction=uniform_fraction)
    estimates = []
    effective = []
    for i in range(replicates):
        if transport is None:
            points = qmc.Sobol(dimension, scramble=True, seed=stream(i+2)).random_base2(production_power)
            weight = np.ones(len(points))
        else:
            points, weight = transport.sample(stream(i+2), production_power)
        values = _matrix(function(points), len(points))*weight[:, None]
        estimates.append(values.mean(0))
        absolute = abs(values)
        effective.append((absolute.sum(0)**2/np.maximum((absolute**2).sum(0), np.finfo(float).tiny)).tolist())
    estimates = np.asarray(estimates)
    return dict(schema='matrix.adaptive.integral.v1', method=method, mean=estimates.mean(0),
        standard_error=estimates.std(0, ddof=1)/np.sqrt(replicates),
        replicate_integrals=estimates, effective_sample_size=effective,
        pilot_evaluations=len(design), production_evaluations=replicates*2**production_power,
        independent_production=True, absolute_proposal_normalization=True,
        proposal=None if transport is None else transport.to_dict(), exploration=exploration)


def genetic_minimize(objective, bounds, *, feasible=lambda x:True, seed=0,
                     population=32, generations=20, elite=2, mutation=.1):
    """Finite-budget constrained genetic search; independent validation is external."""
    bounds = np.asarray(bounds, float)
    if (bounds.ndim!=2 or bounds.shape[1]!=2 or not np.all(np.isfinite(bounds))
            or np.any(bounds[:, 1]<=bounds[:, 0]) or population<4
            or not 1<=elite<population or generations<1 or not 0<mutation<1):
        raise ValueError('finite bounds and genetic-search budget required')
    rng = np.random.default_rng(seed)
    low, span = bounds[:, 0], np.diff(bounds, axis=1).ravel()
    points = low+rng.random((population, len(bounds)))*span
    cache = {}
    def evaluate(x):
        key = x.tobytes()
        if key not in cache:
            value = float(objective(x)) if feasible(x) else np.inf
            if np.isnan(value):
                raise ValueError('nonfinite genetic objective')
            cache[key] = value
        return cache[key]
    history = []
    for generation in range(generations+1):
        values = np.asarray([evaluate(x) for x in points])
        order = np.argsort(values)
        points, values = points[order], values[order]
        history.append(float(values[0]))
        if generation==generations:
            break
        next_points = [x.copy() for x in points[:elite]]
        while len(next_points)<population:
            parents = []
            for _ in range(2):
                tournament = rng.choice(population, size=min(3, population), replace=False)
                parents.append(points[tournament[np.argmin(values[tournament])]])
            fraction = rng.random(len(bounds))
            child = fraction*parents[0]+(1-fraction)*parents[1]
            child += rng.normal(scale=mutation, size=len(bounds))*span
            next_points.append(np.clip(child, low, low+span))
        points = np.asarray(next_points)
    if not np.isfinite(values[0]):
        raise ValueError('no feasible surface found within the genetic budget')
    return dict(x=points[0], fun=float(values[0]), history=history,
        objective_evaluations=len(cache), global_optimum_claimed=False,
        independent_validation_required=True)
