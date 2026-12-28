"""Analytic derivatives of the rational, common-reference PBE MC model.

This module extends PySCF by composition; it never patches an installed file.
The reference remains SA-CASSCF. Each property derivative uses PySCF's
state-specific Lagrangian response, including rotations within the SA space.
Only real, nondegenerate singlet references without density fitting are exposed.
Nuclear gradients are not finite differences. Frequency drivers may difference
these gradients after independent qualification.
"""
import copy
import numpy as np
from pyscf import ao2mo, dft, fci, mcscf, mcpdft
from pyscf.grad import casscf, mcpdft as pdft_grad, sacasscf
from pyscf.mcpdft import otfnal

from pbe_family_bridge import A, SCALE, coefficients, chi_derivative


def state_rdms(mc, ci):
    return fci.direct_spin1.make_rdm12s(ci, mc.ncas, mc.nelecas)


def index(mc, ci):
    dm = fci.direct_spin1.make_rdm1s(ci, mc.ncas, mc.nelecas)
    return float(.5 * sum(np.trace(x-x@x) for x in dm))


def _roots(mc):
    return list(mc.ci) if isinstance(mc.ci, (list, tuple)) else [mc.ci]


def _guard(mc):
    if not mc.converged:
        raise ValueError('The CASSCF reference is not converged.')
    if getattr(mc, 'with_df', None) is not None:
        raise NotImplementedError('Density-fitting auxiliary-basis response')
    if mc.frozen is not None:
        raise NotImplementedError('Frozen-orbital response')
    if mc.nelecas[0] != mc.nelecas[1]:
        raise ValueError('The implemented energy model is restricted to singlets.')
    for ci in _roots(mc):
        if np.iscomplexobj(ci) or abs(np.vdot(ci, ci)-1) > 1e-8:
            raise ValueError('Real normalized CI vectors required.')
        ss = fci.spin_op.spin_square(ci, mc.ncas, mc.nelecas)[0]
        if abs(ss) > 1e-7:
            raise ValueError('A selected reference state is not a singlet.')
    energies = np.atleast_1d(mc.e_mcscf)
    if len(energies) > 1:
        gaps = abs(energies[:, None]-energies)
        if np.min(gaps+np.eye(len(energies))) < 1e-7:
            raise ValueError('Degenerate reference-state response is undefined here.')


def stoll_eval_xc(x_weight, ss_weight, os_weight):
    """LibXC-compatible value/first derivative for Stoll-separated PBE.

    Css = Ec[rhoa,0] + Ec[0,rhob]; Cos = Ec[rhoa,rhob] - Css.
    Zero-spin evaluations contribute derivatives only along the occupied spin.
    Translation and all nuclear grid-response terms remain native PySCF.
    """
    def evaluate(xc_code, rho, spin=1, relativity=0, deriv=1, omega=None,
                 verbose=None):
        if spin != 1 or deriv > 1:
            raise NotImplementedError('Spin-resolved GGA values and first derivatives only')
        rho = np.asarray(rho)
        if rho.shape[0:2] != (2, 4):
            raise ValueError('Expected two GGA spin densities.')
        zero = np.zeros_like(rho[0])
        x = dft.libxc.eval_xc('GGA_X_PBE', rho, spin=1, deriv=deriv)
        c = dft.libxc.eval_xc('GGA_C_PBE', rho, spin=1, deriv=deriv)
        ca = dft.libxc.eval_xc('GGA_C_PBE', (rho[0], zero), spin=1, deriv=deriv)
        cb = dft.libxc.eval_xc('GGA_C_PBE', (zero, rho[1]), spin=1, deriv=deriv)
        total = rho[:, 0].sum(axis=0)
        same = rho[0, 0]*ca[0]+rho[1, 0]*cb[0]
        exc = x_weight*x[0]+os_weight*c[0]
        exc += (ss_weight-os_weight)*np.divide(same, total,
                                              out=np.zeros_like(total), where=total > 0)
        if not deriv:
            return exc, None, None, None
        vrho = x_weight*x[1][0]+os_weight*c[1][0]
        vsigma = x_weight*x[1][1]+os_weight*c[1][1]
        vrho += (ss_weight-os_weight)*np.column_stack((ca[1][0][:, 0], cb[1][0][:, 1]))
        vsigma += (ss_weight-os_weight)*np.column_stack((ca[1][1][:, 0],
                                                       np.zeros_like(total), cb[1][1][:, 2]))
        return exc, (vrho, vsigma, None, None), None, None
    return evaluate


def _on_top_model(mc, chi, b):
    # Equal native hybrid coefficients supply A*CAS + (1-A)*classical.
    # The independent on-top weights are supplied by the local NumInt instance.
    fnal = 't'+otfnal.make_scaled_fnal('PBE', hyb_x=A, hyb_c=A,
                                      fnal_x=1-A, fnal_c=1-A)
    model = mcpdft.CASSCF(mc._scf, fnal, mc.ncas, mc.nelecas,
                         grids_level=mc.otfnal.grids.level)
    roots = _roots(mc)
    if len(roots) > 1:
        model = model.state_average_(list(mc.weights))
    model.fcisolver = copy.deepcopy(mc.fcisolver)
    model.mo_coeff = mc.mo_coeff.copy()
    model.ci = [c.copy() for c in roots] if len(roots) > 1 else roots[0].copy()
    model.e_mcscf = np.array(mc.e_mcscf, copy=True)
    model.e_cas = np.array(mc.e_cas, copy=True)
    model.fcisolver.e_states = np.atleast_1d(mc.e_mcscf).copy()
    model.converged = True
    model.max_memory = mc.max_memory
    model.max_cycle_macro = mc.max_cycle_macro
    model.otfnal.grids = copy.copy(mc.otfnal.grids)
    model.otfnal._numint = copy.copy(model.otfnal._numint)
    model.otfnal._numint.eval_xc = stoll_eval_xc(1-A, 1-A*chi, 1-b*chi)
    return model


def kos_data(mc, ci, eri=None):
    (da, db), (_, ab, _) = state_rdms(mc, ci)
    tensor = ab-np.einsum('pq,rs->pqrs', da, db)
    if eri is None:
        eri = ao2mo.restore(1, mc.get_h2eff(mc.mo_coeff), mc.ncas)
    return float(np.einsum('pqrs,pqrs->', eri, tensor)), tensor, da, db


def _singlet_project(vec, ncas, nelec):
    # The alpha-beta interaction is not spin scalar. Project its action onto
    # the singlet tangent space used by the reference (polynomial in S^2).
    out = np.asarray(vec).copy()
    max_spin = min(nelec[0], ncas-nelec[0])
    for spin in range(1, max_spin+1):
        ss = spin*(spin+1)
        out -= fci.spin_op.contract_ss(out, ncas, nelec)/ss
    return out


def kos_ci_derivative(mc, ci, eri=None):
    if eri is None:
        eri = ao2mo.restore(1, mc.get_h2eff(mc.mo_coeff), mc.ncas)
    _, _, da, db = kos_data(mc, ci, eri)
    zero = np.zeros_like(eri)
    action = .5*fci.direct_uhf.contract_2e((zero, eri, zero), ci,
                                         mc.ncas, mc.nelecas)
    ja = np.einsum('pqrs,rs->pq', eri, da)
    jb = np.einsum('pqrs,pq->rs', eri, db)
    action -= fci.direct_uhf.contract_1e((jb, ja), ci, mc.ncas, mc.nelecas)
    action = _singlet_project(action, mc.ncas, mc.nelecas)
    return 2*(action-np.vdot(ci, action)*ci)


def index_ci_derivative(mc, ci):
    da, db = fci.direct_spin1.make_rdm1s(ci, mc.ncas, mc.nelecas)
    eye = .5*np.eye(mc.ncas)
    action = fci.direct_uhf.contract_1e((eye-da, eye-db), ci, mc.ncas, mc.nelecas)
    return 2*(action-np.vdot(ci, action)*ci)


class _PropertyGradient(pdft_grad.Gradients):
    """Reuse the CASSCF adjoint for a nonlinear CI/orbital property."""
    def __init__(self, mc, state, kind):
        super().__init__(mc, state=state)
        self.kind = kind
        self.e_mcscf = np.atleast_1d(mc.e_mcscf)

    def kernel(self, **kwargs):
        ci = _roots(self.base)
        result = sacasscf.Gradients.kernel(self, ci=ci, **kwargs)
        if not self.converged:
            raise RuntimeError('The analytic property-response equations did not converge.')
        return result

    def get_wfn_response(self, state=None, mo=None, ci=None, eris=None, **kwargs):
        state = self.state if state is None else state
        mc = self.base
        mo = mc.mo_coeff if mo is None else mo
        ci = _roots(mc) if ci is None else ci
        c = ci[state]
        orb = np.zeros((mo.shape[1], mo.shape[1]))
        if self.kind == 'index':
            gci = index_ci_derivative(mc, c)
        else:
            eri = ao2mo.restore(1, mc.get_h2eff(mo), mc.ncas)
            gci = kos_ci_derivative(mc, c, eri)
            _, tensor, _, _ = kos_data(mc, c, eri)
            # Symmetrize only the pair interchange; ERI itself supplies each
            # within-pair symmetry. T is the effective spin-free 2-RDM.
            tensor = tensor+tensor.transpose(2, 3, 0, 1)
            active = mo[:, mc.ncore:mc.ncore+mc.ncas]
            ints = ao2mo.kernel(mc.mol, (active, active, mo, active), compact=False)
            ints = ints.reshape(mc.ncas, mc.ncas, mo.shape[1], mc.ncas)
            gfock = np.zeros_like(orb)
            gfock[:, mc.ncore:mc.ncore+mc.ncas] = np.einsum('uviw,vuwt->it', ints, tensor)
            orb = 2*(gfock-gfock.T)
        g = np.zeros(self.nlag)
        g[:self.ngorb] = mc.pack_uniq_var(orb)
        offset = sum(a*b for a, b in zip(self.na_states[:state], self.nb_states[:state]))
        g[self.ngorb+offset:self.ngorb+offset+c.size] = gci.ravel()
        return g

    def get_ham_response(self, state=None, mo=None, ci=None, atmlst=None, **kwargs):
        mc = self.base
        atmlst = list(range(mc.mol.natm)) if atmlst is None else atmlst
        if self.kind == 'index':
            # At fixed normalized MO coefficients, I depends on CI alone.
            return np.zeros((len(atmlst), 3))
        state = self.state if state is None else state
        mo = mc.mo_coeff if mo is None else mo
        ci = _roots(mc) if ci is None else ci
        _, tensor, _, _ = kos_data(mc, ci[state])
        tensor = tensor+tensor.transpose(2, 3, 0, 1)
        fake = mcscf.CASSCF(mc._scf, mc.ncas, mc.nelecas, ncore=0)
        fake.max_memory = mc.max_memory
        fake._tag_gfock_ov_nonzero = True
        order = list(range(mc.ncore, mc.ncore+mc.ncas))
        order += [i for i in range(mo.shape[1]) if i not in order]
        reordered = mo[:, order]
        fake.get_hcore = lambda: np.zeros((mc.mol.nao, mc.mol.nao))
        fake.fcisolver.make_rdm12 = lambda *a, **k: (np.zeros((mc.ncas, mc.ncas)), tensor)
        # grad_elec supplies differentiated ERIs and the full Pulay term;
        # no nuclear repulsion belongs to this isolated electronic property.
        return casscf.Gradients(fake).grad_elec(mo_coeff=reordered, ci=ci[state], atmlst=atmlst)


class _FrozenCoefficientGradient(pdft_grad.Gradients):
    """One adjoint for the sum of on-top and weighted cumulant terms.

    Both terms have the same SA-CASSCF response operator. Summing their
    right-hand sides before solving is exactly equivalent to summing two
    independently relaxed property gradients; no response term is dropped.
    """
    def __init__(self, mc, state, cumulant_weight):
        super().__init__(mc, state=state)
        self.cumulant_weight = cumulant_weight
        self.cumulant = _PropertyGradient(mc, state, 'kos')

    def get_wfn_response(self, **kwargs):
        response = super().get_wfn_response(**kwargs)
        return response+self.cumulant_weight*self.cumulant.get_wfn_response(**kwargs)

    def get_ham_response(self, **kwargs):
        response = super().get_ham_response(**kwargs)
        return response+self.cumulant_weight*self.cumulant.get_ham_response(**kwargs)


def energy_and_gradient(mc, state, *, with_gradient=True):
    """Energy in hartree and analytic nuclear gradient in hartree/bohr.

    ``mc`` is a converged tPBE CASSCF object carrying the unmodified common
    SA-CASSCF reference. The capped law is refused at its nondifferentiable
    point. Input orbitals/CI, installed PySCF and all functional coefficients
    are preserved. No energy-origin corrections enter these surfaces.
    """
    _guard(mc)
    roots = _roots(mc)
    if state not in range(len(roots)):
        raise IndexError('Unknown reference state')
    weights = np.asarray(mc.weights if len(roots) > 1 else [1.])
    if abs(weights.sum()-1) > 1e-12 or np.any(weights <= 0):
        raise ValueError('Positive normalized reference weights required.')
    descriptor = float(weights @ [index(mc, c) for c in roots])
    coef = coefficients(descriptor)
    chi, b = coef['chi'], coef['CAS_antiparallel']
    if with_gradient and abs(descriptor-SCALE) < 1e-12:
        raise ValueError('The capped mixing law is nondifferentiable at D=2/3.')
    model = _on_top_model(mc, chi, b)
    # Evaluate only the requested state. The reference energies carried by
    # the response object remain the CASSCF eigenvalues, never PDFT energies.
    native_energy, _ = model.energy_tot(state=state)
    model.e_tot = float(weights@np.atleast_1d(mc.e_mcscf))
    kos = kos_data(mc, roots[state])[0]
    energy = float(native_energy+(b-A)*kos)
    info = dict(descriptor=descriptor, coefficients=coef, gradient_method='analytic CASSCF Lagrangian')
    if not with_gradient:
        return energy, None, info
    grad = _FrozenCoefficientGradient(model, state, b-A)
    value = grad.kernel()
    if not grad.converged:
        raise RuntimeError('The on-top gradient response did not converge.')
    dchi = chi_derivative(descriptor)
    if dchi != 0:
        # Fixed-density derivative of the on-top part, including db/dchi.
        db = 2*b*b
        derivative_model = _on_top_model(mc, chi, b)
        derivative_model.otfnal._numint.eval_xc = stoll_eval_xc(0., -A, -b-chi*db)
        from pyscf.mcpdft.mcpdft import energy_tot
        # Isolate the on-top integral, avoiding classical/hybrid constants.
        supplied_ci = roots if len(roots) > 1 else roots[0]
        _, eot = energy_tot(derivative_model, mo_coeff=mc.mo_coeff,
                            ci=supplied_ci, state=state)
        response_factor = db*kos+eot
        ig = sum(w*_PropertyGradient(model, s, 'index').kernel()
                 for s, w in enumerate(weights))
        value += response_factor*dchi*ig
        info['coefficient_response_factor'] = float(response_factor*dchi)
    return energy, value, info
