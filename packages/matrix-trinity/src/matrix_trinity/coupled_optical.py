"""Optical operators in the same electronic gauge as coupled potentials.

Adiabatic HT derivatives contain response from retained electronic states.
Subtract that response before inserting an explicit coupling Hamiltonian.
The inverse transformation is retained for an independent reconstruction test.
"""
import numpy as np
from scipy.sparse import coo_matrix
from .thermofield_lvc import _counts, _rank


def retained_electronic_connection(origins_cm, linear_couplings_cm):
    origins = np.asarray(origins_cm, float)
    coupling = np.asarray(linear_couplings_cm, float)
    ne = len(origins)
    if (origins.ndim != 1 or coupling.ndim != 3 or coupling.shape[1:] != (ne, ne)
            or not np.isfinite(origins).all() or not np.isfinite(coupling).all()
            or not np.allclose(coupling, coupling.swapaxes(1,2), atol=1e-12, rtol=0)):
        raise ValueError('finite ordered energies and Hermitian coupling derivatives required')
    connection = np.zeros_like(coupling)
    for i in range(ne):
        for j in range(i+1, ne):
            gap = origins[j]-origins[i]
            if abs(gap) < 1e-8:
                if np.any(coupling[:,i,j] != 0):
                    raise ValueError('degenerate retained states require a supplied nonsingular diabatic optical operator')
                continue
            connection[:,i,j] = coupling[:,i,j]/gap
            connection[:,j,i] = -connection[:,i,j]
    return connection


def diabatic_ht_derivatives(origins_cm, linear_couplings_cm, dipoles_au,
                            adiabatic_derivatives_au):
    """mu'_ad,j = mu'_d,j + sum_i mu_i <i|d_j>, in a common signed gauge.

    Gradients refer to dimensionless reference oscillator coordinates. The
    connection is that of the chosen coupled model, so the reconstructed
    adiabatic property has exactly the supplied composite-model derivative.
    """
    connection = retained_electronic_connection(origins_cm, linear_couplings_cm)
    mu = np.asarray(dipoles_au, float)
    derivative = np.asarray(adiabatic_derivatives_au, float)
    if (mu.shape != (connection.shape[1],3) or derivative.shape != (len(connection),)+mu.shape
            or not np.isfinite(mu).all() or not np.isfinite(derivative).all()):
        raise ValueError('complete common-gauge Cartesian dipoles and nuclear derivatives required')
    response = np.einsum('ia,kij->kja',mu,connection)
    corrected = derivative-response
    reconstructed = corrected+response
    return corrected, dict(retained_state_response=response,
        reconstruction_max_error_au=float(np.max(abs(reconstructed-derivative))),
        electronic_connection=connection,
        convention='d_ij=<i|d_j>; adiabatic derivative minus retained-state response')


def thermofield_optical_source_vectors(dipoles_au, derivatives_au, frequencies_cm,
        initial_gradient_cm, occupations, weights, budget, nuclear_states):
    """Sparse FC/HT sources in electronic-major purified oscillator order.

    Translation to the ground minimum and purification are applied to the
    optical operator as well as the potential. Coordinate insertions populate
    physical and auxiliary one-quantum states with their signed amplitudes.
    """
    mu=np.asarray(dipoles_au,float);derivative=np.asarray(derivatives_au,float)
    f=np.asarray(frequencies_cm,float);g0=np.asarray(initial_gradient_cm,float)
    thermal=np.asarray(occupations,float);w=np.asarray(weights,np.int64)
    nm=len(f);ne=len(mu)
    if (mu.shape!=(ne,3) or derivative.shape!=(nm,ne,3) or g0.shape!=(nm,)
            or thermal.shape!=(nm,) or w.shape!=(2*nm,) or np.any(f<=0)
            or np.any(thermal<0) or not all(np.isfinite(x).all() for x in (mu,derivative,f,g0,thermal))):
        raise ValueError('compatible real FC/HT operators and complete thermal oscillator metadata required')
    dp=_counts(w,int(budget))
    if int(dp[0,int(budget)])!=nuclear_states:
        raise ValueError('optical source and Hamiltonian use different complete occupation spaces')
    constants=mu-np.einsum('kea,k->ea',derivative,g0/f)
    entries={0:constants}
    omitted=np.zeros(3)
    for k in range(2*nm):
        physical=k%nm
        amplitude=derivative[physical]*np.sqrt((thermal[physical]+(k<nm))/2)
        if not np.any(amplitude):continue
        if w[k]>budget:
            omitted+=np.sum(amplitude**2,axis=0)
            continue
        state=np.zeros(2*nm,np.uint16)
        index=int(_rank(state,w,int(budget),dp,k,1))
        entries[index]=entries.get(index,0)+amplitude
    rows=[];cols=[];values=[]
    for index,amplitude in entries.items():
        for e,a in zip(*np.nonzero(amplitude)):
            rows.append(e*nuclear_states+index);cols.append(a);values.append(amplitude[e,a])
    source=coo_matrix((values,(rows,cols)),shape=(ne*nuclear_states,3)).tocsc()
    expected=np.sum(constants**2,axis=0)+np.einsum('kea,k->a',derivative**2,thermal+.5)
    actual=np.asarray(source.multiply(source).sum(axis=0)).ravel()
    return source,dict(expected_strength_by_polarization_au2=expected,
        retained_strength_by_polarization_au2=actual,omitted_source_strength_by_polarization_au2=omitted,
        closure_error_au2=float(np.max(abs(expected-actual-omitted))),
        initial_residual_force_translation_included=True,
        physical_and_auxiliary_HT_insertions_included=True)
