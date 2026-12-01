"""Analytic native ZAFF correction Hessians, including switches and B prime.

Cartesian lengths are in angstrom. Factor definitions and first derivatives
are checked against the production evaluator before using these columns.
"""

import numpy as np
from types import SimpleNamespace
from matrix_chem.primitive_coordinates import eval_primitives, primitive_b_matrix
from matrix_zaff.basic_primitive_derivative import analytic_basic_primitive_second_derivative
from .asymptotic_pic import periodic_outer_window


class NativeCorrectionHessianDesign:
    def __init__(self, p, f, fac):
        self.p = p
        self.f = f
        self.fac = fac
        self.q0 = np.array(f.equilibrium_values)
        bond = {frozenset(t.atoms): i for i, t in enumerate(p) if t.kind == "bond"}
        fun = {x.primitive_type_id: x for x in f.functional_parameters}
        self.radial_parameters = {i: fun[f.primitive_type_ids[i]] for i in bond.values()}
        self.alpha = {}
        for i, parameter in self.radial_parameters.items():
            values = dict(parameter.parameters)
            self.alpha[i] = (values["P"]/values["R0"] if parameter.form == "inverse_power_stretch" else values["ALPHA"])
        self.supports = []
        for t in p:
            a = t.atoms
            edges = (
                [a]
                if t.kind == "bond"
                else list(zip(a[:-1], a[1:]))
                if t.kind == "dihedral"
                else [(a[0], a[1]), (a[1], a[2])]
                if t.kind == "angle"
                else [(a[0], z) for z in a[1:]]
            )
            self.supports.append({bond[frozenset(e)] for e in edges})

    def native_radial_jet(self, index, distance):
        """Use the parent ZAFF radial function, including inverse powers."""
        parameter=self.radial_parameters[index];values=dict(parameter.parameters)
        if parameter.form == 'inverse_power_stretch':
            p,r0=values['P'],values['R0'];reference=self.q0[index]
            ratio=(r0/distance)**p;at_reference=(r0/reference)**p
            scale=p*at_reference/reference
            return ((at_reference-ratio)/scale,p*ratio/distance/scale,
                    -p*(p+1)*ratio/distance**2/scale)
        alpha=self.alpha[index];delta=distance-self.q0[index]
        first=np.exp(-alpha*delta)
        return -np.expm1(-alpha*delta)/alpha,first,-alpha*first

    def weighted_value(self, x, coefficients):
        """Sum native E/G/H before the Cartesian transformation.

        This avoids allocating a (terms, primitives, primitives) tensor and
        differentiating identical factors repeatedly for a resident PES.
        Units agree with ``value``: Cartesian derivatives use angstrom.
        """
        x=np.asarray(x,float);c=np.asarray(coefficients,float)
        if c.shape!=(len(self.fac),) or not np.all(np.isfinite(c)):
            raise ValueError('one finite weight per native correction required')
        if not hasattr(self,'_weighted_catalog'):
            terms=[tuple(tuple(t) if len(t)==6 else tuple(t)+(0.,0.) for t in f) for f in self.fac]
            unique=tuple(dict.fromkeys(t for f in terms for t in f));lookup={t:i for i,t in enumerate(unique)}
            indices=np.full((len(terms),max(map(len,terms),default=0)),len(unique),int)
            bonds=tuple(self.alpha);positions={b:i for i,b in enumerate(bonds)}
            support=np.zeros((len(terms),len(bonds)))
            for j,term in enumerate(terms):
                indices[j,:len(term)]=[lookup[t] for t in term]
                for b in set().union(*(self.supports[t[0]] for t in term)):
                    support[j,positions[b]]=1.
            self._weighted_catalog=unique,indices,bonds,support
        unique,indices,bonds,support=self._weighted_catalog
        q=eval_primitives(self.p,x);delta=q-self.q0;dim=len(q)
        values=np.ones(len(unique)+1);first=np.zeros(len(unique)+1);second=np.zeros(len(unique)+1)
        axes=np.zeros(len(unique)+1,int)
        for j,(i,form,power,n,start,end) in enumerate(unique):
            z=delta[i]
            if form=='native':
                if self.p[i].kind=='bond':
                    v,d,h=self.native_radial_jet(i,q[i])
                elif self.p[i].kind=='angle':
                    sn=np.sin(self.q0[i]);v=(np.cos(self.q0[i])-np.cos(q[i]))/sn
                    d=np.sin(q[i])/sn;h=np.cos(q[i])/sn
                else:v=np.sin(z);d=np.cos(z);h=-v
            elif form=='inverse_distance':
                a=self.q0[i]**2;v=a*(1/self.q0[i]-1/q[i]);d=a/q[i]**2;h=-2*a/q[i]**3
            elif form=='sin':v=np.sin(n*z);d=n*np.cos(n*z);h=-n*n*v
            elif form=='one_minus_cos':v=1-np.cos(n*z);d=n*np.sin(n*z);h=n*n*np.cos(n*z)
            elif form=='jet_cos':
                v=np.cos(n*z)-1+n*n*(1-np.cos(z));d=-n*np.sin(n*z)+n*n*np.sin(z)
                h=-n*n*np.cos(n*z)+n*n*np.cos(z)
            elif form=='jet_sin':
                v=np.sin(n*z)-n*np.sin(z);d=n*(np.cos(n*z)-np.cos(z))
                h=-n*n*np.sin(n*z)+n*np.sin(z)
            elif form=='outer_window':
                if self.p[i].kind!='dihedral' or power!=1 or n!=1:
                    raise ValueError('outer window requires a unit-power dihedral factor')
                v,d,h=periodic_outer_window(z,start,end)
            else:raise ValueError(form)
            values[j]=v**power;first[j]=power*v**(power-1)*d
            second[j]=power*v**(power-1)*h+(power*(power-1)*v**(power-2)*d*d if power>1 else 0.)
            axes[j]=i
        alpha=np.array([self.alpha[b] for b in bonds]);db=delta[list(bonds)]
        logs=-(alpha*db)**4;lg=-4*alpha**4*db**3;lh=-12*alpha**4*db**2
        weights=c*np.exp(support@logs);products=values[indices]
        energies=weights*np.prod(products,axis=1)
        g=np.zeros(dim);h=np.zeros((dim,dim))
        for pos in range(indices.shape[1]):
            axis=axes[indices[:,pos]]
            rest=np.prod(products[:,:pos],axis=1)*np.prod(products[:,pos+1:],axis=1)
            term_gradient=weights*rest*first[indices[:,pos]]
            g+=np.bincount(axis,weights=term_gradient,minlength=dim)
            np.add.at(h,(axis,axis),weights*rest*second[indices[:,pos]])
            for k,b in enumerate(bonds):
                cross=np.bincount(axis,weights=term_gradient*support[:,k]*lg[k],minlength=dim)
                h[:,b]+=cross;h[b,:]+=cross
            for other in range(pos+1,indices.shape[1]):
                rest_pair=np.prod(products[:,:pos],axis=1)*np.prod(products[:,pos+1:other],axis=1)*np.prod(products[:,other+1:],axis=1)
                mixed=weights*rest_pair*first[indices[:,pos]]*first[indices[:,other]]
                other_axis=axes[indices[:,other]]
                np.add.at(h,(axis,other_axis),mixed);np.add.at(h,(other_axis,axis),mixed)
        sums=support.T@energies
        g[list(bonds)]+=lg*sums
        h[np.ix_(bonds,bonds)]+=lg[:,None]*(support.T@(energies[:,None]*support))*lg[None,:]+np.diag(lh*sums)
        b=primitive_b_matrix(self.p,x);cartesian=b.T@h@b
        for i,t in enumerate(self.p):
            obj=SimpleNamespace(function={'bond':'R','angle':'A','dihedral':'D','out_of_plane':'U'}[t.kind],
                                atoms=tuple(k+1 for k in t.atoms))
            for a,k,v in analytic_basic_primitive_second_derivative(obj,x).entries:
                cartesian[a,k]+=g[i]*v
        return float(np.sum(energies)),b.T@g,(cartesian+cartesian.T)/2

    def value(self, x):
        q = eval_primitives(self.p, x)
        B = primitive_b_matrix(self.p, x)
        dim = len(q)
        nf = len(self.fac)
        BP = np.zeros((dim, x.size, x.size))
        for i, t in enumerate(self.p):
            obj = SimpleNamespace(
                function={"bond": "R", "angle": "A", "dihedral": "D", "out_of_plane": "U"}[t.kind],
                atoms=tuple(k + 1 for k in t.atoms),
            )
            for a, b, z in analytic_basic_primitive_second_derivative(obj, x).entries:
                BP[i, a, b] = z
        ev = np.zeros(nf)
        eg = np.zeros((nf, dim))
        eh = np.zeros((nf, dim, dim))
        for k, fac in enumerate(self.fac):
            v = []
            d = []
            h = []
            indices = []
            for raw_factor in fac:
                if len(raw_factor) == 4:
                    i, form, power, n = raw_factor
                    window_start = window_end = 0.0
                elif len(raw_factor) == 6:
                    i, form, power, n, window_start, window_end = raw_factor
                else:
                    raise ValueError("native correction factor must have four or six fields")
                z = q[i] - self.q0[i]
                if form == "native":
                    if self.p[i].kind == "bond":
                        v0, d0, h0 = self.native_radial_jet(i,q[i])
                    elif self.p[i].kind == "angle":
                        sn = np.sin(self.q0[i])
                        v0 = (np.cos(self.q0[i]) - np.cos(q[i])) / sn
                        d0 = np.sin(q[i]) / sn
                        h0 = np.cos(q[i]) / sn
                    else:
                        v0 = np.sin(z)
                        d0 = np.cos(z)
                        h0 = -np.sin(z)
                elif form == "inverse_distance":
                    a = self.q0[i] ** 2
                    v0 = a * (1 / self.q0[i] - 1 / q[i])
                    d0 = a / q[i] ** 2
                    h0 = -2 * a / q[i] ** 3
                elif form == "sin":
                    v0 = np.sin(n * z)
                    d0 = n * np.cos(n * z)
                    h0 = -n * n * v0
                elif form == "one_minus_cos":
                    v0 = 1 - np.cos(n * z)
                    d0 = n * np.sin(n * z)
                    h0 = n * n * np.cos(n * z)
                elif form == "jet_cos":
                    v0 = np.cos(n * z) - 1 + n * n * (1 - np.cos(z))
                    d0 = -n * np.sin(n * z) + n * n * np.sin(z)
                    h0 = -n * n * np.cos(n * z) + n * n * np.cos(z)
                elif form == "jet_sin":
                    v0 = np.sin(n * z) - n * np.sin(z)
                    d0 = n * (np.cos(n * z) - np.cos(z))
                    h0 = -n * n * np.sin(n * z) + n * np.sin(z)
                elif form == "outer_window":
                    if self.p[i].kind != "dihedral" or power != 1 or n != 1:
                        raise ValueError("outer window requires a unit-power dihedral factor")
                    v0, d0, h0 = periodic_outer_window(z, window_start, window_end)
                else:
                    raise ValueError(form)
                v.append(v0**power)
                d.append(power * v0 ** (power - 1) * d0)
                h.append(
                    power * v0 ** (power - 1) * h0
                    + (power * (power - 1) * v0 ** (power - 2) * d0 * d0 if power > 1 else 0)
                )
                indices.append(i)
            val = np.prod(v)
            gq = np.zeros(dim)
            hq = np.zeros((dim, dim))
            for j, i in enumerate(indices):
                rest = np.prod([vv for l, vv in enumerate(v) if l != j])
                gq[i] += d[j] * rest
                hq[i, i] += h[j] * rest
                for l, m in enumerate(indices):
                    if j != l:
                        hq[i, m] += (
                            d[j]
                            * d[l]
                            * np.prod([vv for z, vv in enumerate(v) if z != j and z != l])
                        )
            sup = set().union(*(self.supports[i] for i in indices))
            log = 0.0
            lg = np.zeros(dim)
            lh = np.zeros(dim)
            for i in sup:
                a = self.alpha[i]
                z = q[i] - self.q0[i]
                log -= (a * z) ** 4
                lg[i] = -4 * a**4 * z**3
                lh[i] = -12 * a**4 * z * z
            sw = np.exp(log)
            ev[k] = sw * val
            eg[k] = sw * (gq + val * lg)
            eh[k] = sw * (
                hq + np.outer(lg, gq) + np.outer(gq, lg) + val * (np.outer(lg, lg) + np.diag(lh))
            )
        gc = eg @ B
        hc = np.einsum("ia,kij,jb->kab", B, eh, B, optimize=True) + np.einsum(
            "ki,iab->kab", eg, BP, optimize=True
        )
        return ev, gc.T, hc.transpose(1, 2, 0)


def asymptotic_pic_correction_hessian_design(field, primitives, coordinates_angstrom, factors):
    """Return Cartesian Hessians (3N, 3N, terms) for production native factors."""
    from .asymptotic_pic import asymptotic_pic_correction_design

    energy, gradient = asymptotic_pic_correction_design(
        field,
        primitives,
        coordinates_angstrom,
        factors,
    )
    basis = NativeCorrectionHessianDesign(
        primitives,
        field,
        [tuple((t.primitive_index, t.form, t.power, t.harmonic,
                t.window_start, t.window_end) for t in term) for term in factors],
    )
    e, g, h = basis.value(np.asarray(coordinates_angstrom, dtype=float))
    if not (
        np.allclose(e, energy, atol=1e-12, rtol=1e-10)
        and np.allclose(g, gradient, atol=1e-11, rtol=1e-9)
    ):
        raise ValueError("native Hessian factors disagree with production E/G")
    return (h + h.swapaxes(0, 1)) / 2
