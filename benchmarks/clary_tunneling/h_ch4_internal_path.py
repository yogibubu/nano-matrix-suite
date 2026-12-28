"""Bond-adapted nonredundant valence surfaces for the CBE H + CH4 application.

The physical IRC remains mass-weighted Cartesian steepest descent. Transverse
harmonic surfaces use internal coordinates with independent breaking C--H and
forming H--H stretches. This is a specified molecular chart, not an automatic
ESALC generator. No signed frequency is clipped or replaced by its magnitude.
"""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import null_space
from qualify_public_pes import gradient, hessian, BOHR_ANG, EH_KCAL


def rigid_basis(xyz, masses):
    r = xyz-np.average(xyz, axis=0, weights=masses)
    vectors = [np.tile(a, (len(r), 1))*np.sqrt(masses[:, None]) for a in np.eye(3)]
    vectors += [np.cross(a, r)*np.sqrt(masses[:, None]) for a in np.eye(3)]
    return np.column_stack([v.ravel() for v in vectors])


@dataclass(frozen=True)
class HCH4ValenceChart:
    """12 regular coordinates, using spectator H atoms to define the body axes.

    Atom order: transferring H, C, spectator H x3, incoming H. Three Cartesian
    components of each bond vector are encoded with regular spherical angles;
    neither polar axis is the collinear reactive C--H--H axis. The last radial
    coordinate is H--H, not C--incoming-H. Translational and rotational kinetic
    contributions of this body-frame gauge are projected out of the metric.
    """
    origin: np.ndarray
    axes: np.ndarray
    q: np.ndarray

    @classmethod
    def from_geometry(cls, xyz):
        xyz = np.asarray(xyz, float)
        if xyz.shape != (6, 3) or not np.all(np.isfinite(xyz)):
            raise ValueError('finite six-atom geometry required')
        r = xyz-xyz[1]
        ez = r[2]/np.linalg.norm(r[2])
        ex = r[3]-ez*(ez@r[3])
        if np.linalg.norm(ex) < 1e-8:
            raise ValueError('spectator reference atoms must be noncollinear')
        ex /= np.linalg.norm(ex)
        ey = np.cross(ez, ex)
        q = [np.linalg.norm(r[2]), np.linalg.norm(r[3]),
             np.arccos(np.clip(r[3]@ez/np.linalg.norm(r[3]), -1., 1.))]
        for j in [0, 4, 5]:
            delta = r[j] if j != 5 else r[5]-r[0]
            radius = np.linalg.norm(delta)
            if radius <= 1e-8:
                raise ValueError('bond length must be positive')
            theta = np.arccos(np.clip(delta@ez/radius, -1., 1.))
            if abs(np.sin(theta)) < 1e-6:
                raise ValueError('valence chart polar singularity')
            q.extend([radius, theta, np.arctan2(delta@ey, delta@ex)])
        return cls(xyz[1].copy(), np.array([ex, ey, ez]), np.array(q))

    def reconstruct(self, q):
        q = np.asarray(q, float)
        if q.shape != (12,) or not np.all(np.isfinite(q)):
            raise ValueError('12 finite internal coordinates required')
        x = np.zeros((6, 3))
        x[2, 2] = q[0]
        x[3] = q[1]*np.array([np.sin(q[2]), 0., np.cos(q[2])])
        for i, j in enumerate([0, 4, 5]):
            radius, theta, phi = q[3+3*i:6+3*i]
            x[j] = radius*np.array([np.sin(theta)*np.cos(phi),
                                   np.sin(theta)*np.sin(phi), np.cos(theta)])
        x[5] += x[0]
        return x@self.axes+self.origin

    def jacobian(self, step=1e-4):
        return np.column_stack([(self.reconstruct(self.q+e)-self.reconstruct(self.q-e)).ravel()/(2*step)
                                for e in np.eye(len(self.q))*step])


@dataclass(frozen=True)
class EthaneValenceChart:
    """21-coordinate valence chart with C--C, C--H and forming H--H bonds."""
    origin: np.ndarray
    axes: np.ndarray
    q: np.ndarray

    @classmethod
    def from_geometry(cls, xyz):
        xyz=np.asarray(xyz,float)
        if xyz.shape!=(9,3) or not np.all(np.isfinite(xyz)):
            raise ValueError('finite nine-atom geometry required')
        origin=xyz[0].copy(); ez=xyz[1]-origin;ez/=np.linalg.norm(ez)
        ex=xyz[3]-origin;ex-=ez*(ex@ez)
        if np.linalg.norm(ex)<1e-8:raise ValueError('noncollinear spectator references required')
        ex/=np.linalg.norm(ex);ey=np.cross(ez,ex)
        vector=xyz[3]-origin
        q=[np.linalg.norm(xyz[1]-origin),np.linalg.norm(vector),np.arccos(vector@ez/np.linalg.norm(vector))]
        for atom,parent in [(2,0),(4,0),(5,1),(6,1),(7,1),(8,2)]:
            delta=xyz[atom]-xyz[parent];r=np.linalg.norm(delta)
            theta=np.arccos(np.clip(delta@ez/r,-1.,1.))
            if abs(np.sin(theta))<1e-6:raise ValueError('valence chart polar singularity')
            q.extend([r,theta,np.arctan2(delta@ey,delta@ex)])
        return cls(origin,np.array([ex,ey,ez]),np.array(q))

    def reconstruct(self,q):
        q=np.asarray(q,float)
        if q.shape!=(21,) or not np.all(np.isfinite(q)):raise ValueError('21 finite coordinates required')
        x=np.zeros((9,3));x[1,2]=q[0];x[3]=q[1]*np.array([np.sin(q[2]),0.,np.cos(q[2])])
        for i,(atom,parent) in enumerate([(2,0),(4,0),(5,1),(6,1),(7,1),(8,2)]):
            r,t,p=q[3+3*i:6+3*i]
            x[atom]=x[parent]+r*np.array([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)])
        return x@self.axes+self.origin

    def jacobian(self,step=1e-4):
        return np.column_stack([(self.reconstruct(self.q+e)-self.reconstruct(self.q-e)).ravel()/(2*step)
                                for e in np.eye(21)*step])


@dataclass(frozen=True)
class FormaldehydeValenceChart:
    """Six regular CO/CH/HH valence coordinates, atom order C,O,H,H.

    The forming HH distance is independent of the retained CH distance.
    A body-frame gauge fixes CO on z and the first CH in the xz plane.
    The relative HH vector uses regular spherical coordinates in that frame.
    """
    origin: np.ndarray
    axes: np.ndarray
    q: np.ndarray

    @classmethod
    def from_geometry(cls, xyz):
        xyz=np.asarray(xyz,float)
        if xyz.shape!=(4,3) or not np.all(np.isfinite(xyz)):
            raise ValueError('finite four-atom COHH geometry required')
        origin=xyz[0].copy();co=xyz[1]-origin;ch=xyz[2]-origin;hh=xyz[3]-xyz[2]
        lengths=np.array([np.linalg.norm(v) for v in [co,ch,hh]])
        if np.min(lengths)<1e-8:raise ValueError('positive CO, CH and HH lengths required')
        ez=co/lengths[0];ex=ch-ez*(ch@ez)
        if np.linalg.norm(ex)<1e-8:raise ValueError('CO and reference CH must be noncollinear')
        ex/=np.linalg.norm(ex);ey=np.cross(ez,ex)
        theta=np.arccos(np.clip(hh@ez/lengths[2],-1.,1.))
        if abs(np.sin(theta))<1e-6:raise ValueError('HH valence chart polar singularity')
        q=np.array([lengths[0],lengths[1],np.arccos(np.clip(ch@ez/lengths[1],-1.,1.)),
                    lengths[2],theta,np.arctan2(hh@ey,hh@ex)])
        return cls(origin,np.array([ex,ey,ez]),q)

    def reconstruct(self,q):
        q=np.asarray(q,float)
        if q.shape!=(6,) or not np.all(np.isfinite(q)):raise ValueError('six finite coordinates required')
        x=np.zeros((4,3));x[1,2]=q[0]
        x[2]=q[1]*np.array([np.sin(q[2]),0.,np.cos(q[2])])
        x[3]=x[2]+q[3]*np.array([np.sin(q[4])*np.cos(q[5]),np.sin(q[4])*np.sin(q[5]),np.cos(q[4])])
        return x@self.axes+self.origin

    def jacobian(self,step=1e-4):
        return np.column_stack([(self.reconstruct(self.q+e)-self.reconstruct(self.q-e)).ravel()/(2*step)
                                for e in np.eye(6)*step])


def valence_chart(xyz):
    if len(xyz)==4:return FormaldehydeValenceChart.from_geometry(xyz)
    if len(xyz)==6:return HCH4ValenceChart.from_geometry(xyz)
    if len(xyz)==9:return EthaneValenceChart.from_geometry(xyz)
    raise ValueError('this molecular campaign supports four, six or nine atoms')


def valence_transverse_modes(pes, xyz, masses, *, step=1e-4):
    """Partial potential Hessian and horizontal molecular metric on a valence surface.

    Direct differentiation of V(x(q)) includes grad(V).d2x/dq2. This term is
    essential away from stationary points. Removing it recovers a different,
    Cartesian-equivalent harmonic model, not the internal valence surface.
    Returned vectors are horizontal mass-weighted Cartesian displacements.
    """
    masses = np.asarray(masses, float)
    if masses.shape != (len(xyz),) or np.any(masses <= 0) or not np.all(np.isfinite(masses)):
        raise ValueError('matching positive finite masses required')
    if not np.isfinite(step) or step <= 0:
        raise ValueError('positive finite differentiation step required')
    chart = valence_chart(xyz)
    fun = lambda q: pes(chart.reconstruct(q))
    hq = hessian(fun, chart.q, step)
    gq = gradient(fun, chart.q, h=step)
    roots = np.repeat(np.sqrt(masses), 3)
    j = chart.jacobian(step)
    vibration = null_space(rigid_basis(xyz, masses).T)
    horizontal = vibration@(vibration.T@(roots[:, None]*j))
    metric = horizontal.T@horizontal
    ev, u = np.linalg.eigh(metric)
    if ev[0] <= 1e-10*ev[-1]:
        raise ValueError('ill-conditioned internal molecular metric')
    invroot = (u/np.sqrt(ev))@u.T
    normal = invroot@gq
    if np.linalg.norm(normal) <= 1e-9:
        raise ValueError('nonstationary path point required; use saddle unstable mode at TS')
    normal /= np.linalg.norm(normal)
    transverse = null_space(normal[None, :])
    values, vec = np.linalg.eigh(transverse.T@invroot@hq@invroot@transverse)
    frequencies = np.sign(values)*np.sqrt(abs(values)*BOHR_ANG**2/EH_KCAL)*5140.4871437158
    return dict(frequencies_cm=frequencies, mass_weighted_vectors=horizontal@invroot@transverse@vec,
                partial_hessian=hq, gradient=gq, metric=metric, chart=chart,
                metric_condition=float(ev[-1]/ev[0]),
                definition='bond_adapted_internal_valence_surface',
                negative_mode_count=int(np.count_nonzero(values < 0)))


def adaptive_irc(pes, xyz, masses, unstable_mode, sign, *, length=4.,
                 initial_arc=.01, max_step=.01, rtol=2e-9, atol=2e-10,
                 gradient_stop=None, maximum_rhs_calls=None, return_partial_on_budget=False):
    """Adaptive integration of the physical mass-weighted Cartesian IRC.

    Arc length is angstrom sqrt(amu); the displaced saddle is the initial
    condition. A separate initial-displacement check is needed for full IRC
    convergence. The normalized gradient is never replaced by a chart gradient.
    """
    if sign not in (-1, 1) or length <= 0 or initial_arc <= 0:
        raise ValueError('positive length/displacement and branch sign +/-1 required')
    if gradient_stop is not None and (not np.isfinite(gradient_stop) or gradient_stop<=1e-9):
        raise ValueError('endpoint gradient threshold must exceed numerical zero')
    if maximum_rhs_calls is not None and (not isinstance(maximum_rhs_calls,int) or maximum_rhs_calls<1):
        raise ValueError('positive finite IRC RHS budget required')
    roots = np.repeat(np.sqrt(masses), 3)
    calls=0
    def descent(_arc, x):
        nonlocal calls
        calls+=1
        if maximum_rhs_calls is not None and calls>maximum_rhs_calls:
            raise RuntimeError('prescribed IRC RHS budget exceeded; no path extrapolation allowed')
        g = gradient(lambda v: pes(v.reshape(np.asarray(xyz).shape)), x/roots, h=1e-4)/roots
        norm = np.linalg.norm(g)
        if norm <= 1e-9:
            raise ValueError('IRC gradient vanished; fragment endpoint reached')
        return -g/norm
    x0 = np.asarray(xyz).ravel()*roots+sign*initial_arc*np.asarray(unstable_mode)
    events=None
    if gradient_stop is not None:
        def endpoint(_arc,x):
            g=gradient(lambda v:pes(v.reshape(np.asarray(xyz).shape)),x/roots,h=1e-4)/roots
            return np.linalg.norm(g)-gradient_stop
        endpoint.terminal=True
        endpoint.direction=-1
        events=endpoint
    if return_partial_on_budget:
        if maximum_rhs_calls is None:
            raise ValueError('partial IRC return requires an explicit RHS budget')
        from scipy.integrate import DOP853, OdeSolution
        from scipy.optimize import brentq
        from types import SimpleNamespace
        solver=DOP853(descent,initial_arc,x0,initial_arc+length,
            max_step=max_step,rtol=rtol,atol=atol)
        times=[initial_arc];states=[x0.copy()];pieces=[];status=0;message='requested interval completed'
        while solver.status=='running':
            try:
                solver.step()
            except RuntimeError as exc:
                if 'RHS budget exceeded' not in str(exc):raise
                status=2;message=str(exc);break
            if solver.status=='failed':raise RuntimeError('bounded IRC integrator failed')
            dense=solver.dense_output();last_t=solver.t;last_x=solver.y.copy()
            if events is not None and endpoint(last_t,last_x)<=0:
                last_t=brentq(lambda t:endpoint(t,dense(t)),times[-1],last_t)
                last_x=dense(last_t);status=1;message='endpoint gradient threshold reached'
            pieces.append(dense);times.append(last_t);states.append(last_x)
            if status==1:break
        if not pieces:raise RuntimeError('IRC budget cannot complete its first integration step')
        sol=SimpleNamespace(t=np.array(times),y=np.array(states).T,
            sol=OdeSolution(times,pieces),status=status,message=message,success=True,
            requested_interval_completed=bool(status==0),rhs_calls=calls)
    else:
        sol = solve_ivp(descent, (initial_arc, initial_arc+length), x0,
                        method='DOP853', max_step=max_step, rtol=rtol, atol=atol,
                        dense_output=True, events=events)
        if not sol.success:
            raise RuntimeError(sol.message)
    return sol, descent
