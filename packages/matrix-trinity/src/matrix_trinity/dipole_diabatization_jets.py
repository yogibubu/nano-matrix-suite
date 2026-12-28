"""Analytic first derivatives of the existing two-state dipole diabatization.

This produces a local energy/operator jet, not derivative coupling vectors or
an independently validated molecular potential. No electronic data are fitted.
"""
import numpy as np
from .dipole_diabatization import _real, dipole_quasidiabatic_pair


def dipole_quasidiabatic_first_jet(energies, dipoles, energy_gradients,
                                  dipole_gradients, *, anchor_dipoles,
                                  coordinate_basis_id, coordinate_units,
                                  **qualification):
    """Differentiate H_d=U.T E U and mu_d=U.T mu in one signed gauge.

    Gradient axes are (coordinate,state[,Cartesian dipole component]). The
    eigenvector connection follows from the nondegenerate dipole Gram matrix,
    including derivatives of its rotation in BOTH energies and optical moments.
    """
    e, mu = _real(energies,'energies'), _real(dipoles,'dipoles')
    de = _real(energy_gradients,'energy gradients')
    dm = _real(dipole_gradients,'dipole gradients')
    if de.ndim != 2 or de.shape[1] != 2 or dm.shape != (len(de),2,3):
        raise ValueError('coordinate by two-state energy/dipole derivatives required')
    if (not coordinate_basis_id or isinstance(coordinate_units,str)
            or len(coordinate_units)!=len(de) or not all(coordinate_units)):
        raise ValueError('explicit coordinate identity and one unit per coordinate required')
    origin = dipole_quasidiabatic_pair(e,mu,anchor_dipoles=anchor_dipoles,**qualification)
    u = origin['adiabatic_to_diabatic']
    h, mud = origin['hamiltonian'], origin['transition_dipoles']
    gram_values = np.diag(u.T@(mu@mu.T)@u)
    gap = gram_values[1]-gram_values[0]
    if abs(gap)<=qualification.get('minimum_relative_gram_gap',1e-8)*max(gram_values):
        raise ValueError('degenerate dipole Gram frame cannot define its local derivative')
    dh, dmu, connection = [], [], []
    for gradient,derivative in zip(de,dm,strict=True):
        dg = derivative@mu.T+mu@derivative.T
        rotated = u.T@dg@u
        omega = np.array([[0.,rotated[0,1]/gap],[-rotated[0,1]/gap,0.]])
        value = u.T@np.diag(gradient)@u+omega.T@h+h@omega
        dh.append(.5*(value+value.T))
        dmu.append(omega.T@mud+u.T@derivative)
        connection.append(omega)
    return dict(origin,hamiltonian_gradients=np.asarray(dh),
        transition_dipole_gradients=np.asarray(dmu),
        gram_frame_connection=np.asarray(connection),
        coordinate_basis_id=coordinate_basis_id,coordinate_units=list(coordinate_units),
        scope='analytic local dipole-quasidiabatic first jet; molecular finite-displacement validation is separate')
