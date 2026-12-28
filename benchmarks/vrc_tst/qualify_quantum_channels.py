"""Independent VRC channel-projection/scattering checks. No electronic jobs."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from qualify_rigid_water import verify_host, save


def make_surface(*, anisotropy=0., channels=1):
    import numpy as np
    from numpy.polynomial.legendre import leggauss
    from matrix_gf.harmonic import CM_PER_HARTREE
    from matrix_kinetics import VRCChannelSurface
    z, w = leggauss(8)
    b = np.stack([np.ones(len(z)), np.sqrt(3)*z], axis=1)[:, :channels]
    thresholds = np.diag([0., 200.][:channels])
    binding = SimpleNamespace(coordinate_id='analytic-relative-coordinate',
        original_atom_order=lambda xyz: xyz)
    def geometry(x):
        xyz = np.zeros((len(x), len(z), 2, 3))
        xyz[:, :, 1, 0] = x[:, None]
        xyz[:, :, 1, 1] = z
        return xyz
    def interaction(xyz):
        return 120/np.cosh(xyz[:, 1, 0])**2*(1+anisotropy*xyz[:, 1, 1])/CM_PER_HARTREE
    return VRCChannelSurface(binding, interaction, geometry, b, w/2,
        lambda x: np.broadcast_to(thresholds, (len(x), channels, channels)),
        thresholds, thresholds, 'analytic-angular-eckart', 'separated-zero',
        'Legendre-l0-l1', 'flat_measure_complete')


def exact_probability(energy):
    import numpy as np
    from scipy.special import expit
    e = np.asarray(energy, float)
    # Exact symmetric Eckart barrier, -K d²/dx² + V0 sech²(x).
    k = np.pi*np.sqrt(np.maximum(e, 1.e-300)/40.)
    delta = np.pi*np.sqrt(120./40.-.25)
    log_sinh = k + np.log(-np.expm1(-2*k)) - np.log(2.)
    log_cosh = np.logaddexp(delta, -delta)-np.log(2.)
    return np.where(e > 0, expit(2*(log_sinh-log_cosh)), 0.)


def independent_coupled_ode(energy):
    """Continuum outgoing-wave boundary matching, independent of grid resolvent."""
    import numpy as np
    from scipy.integrate import solve_ivp
    thresholds = np.array([0., 200.])
    k = np.sqrt((energy-thresholds)/40.)
    def rhs(x, raw):
        y = raw.reshape(4, 2)
        v = np.diag(thresholds) + 120/np.cosh(x)**2*np.array([[1., .4/np.sqrt(3)], [.4/np.sqrt(3), 1.]])
        return np.concatenate((y[2:], (v-energy*np.eye(2))@y[:2]/40.)).ravel()
    initial = np.concatenate((np.eye(2), 1j*np.diag(k))).ravel()
    sol = solve_ivp(rhs, (12., -12.), initial, rtol=2.e-10, atol=2.e-12, method='DOP853')
    if not sol.success:
        raise RuntimeError(sol.message)
    y = sol.y[:, -1].reshape(4, 2)
    incoming = .5*(y[:2] + y[2:]/(1j*k[:, None]))
    transmitted = np.linalg.inv(incoming)
    return np.sum(abs(transmitted)**2*k[:, None]/k[None, :])


def run(output):
    import numpy as np
    from scipy.integrate import quad
    from matrix_kinetics import VRCQuantumSector, run_vrc_quantum_channels
    from matrix_kinetics.coupled_channels import coupled_channel_transmission
    from matrix_kinetics.rates import HC_OVER_KB_CM_K, C_CM_S
    host = verify_host()
    output.mkdir(parents=True, exist_ok=True)
    target = output/'quantum_validation.json'
    import matrix_kinetics.vrc_quantum as implementation
    identity = hashlib.sha256(Path(__file__).read_bytes() +
        Path(implementation.__file__).read_bytes()).hexdigest()
    if target.exists():
        prior = json.loads(target.read_text())
        if prior.get('implementation_sha256') != identity:
            raise ValueError('saved benchmark belongs to another implementation; preserve it and choose a new output directory')
        if not prior['qualified']:
            raise RuntimeError('saved benchmark did not qualify')
        print(target.read_text()); return
    energy = np.arange(0., 2400.1, 2.)
    temperature = np.array([30., 100., 300.])
    controls = dict(energies_cm=energy, temperatures_K=temperature,
        log_reactant_partition=np.zeros(3), reactant_reference_volume_cm3=1.e-20,
        energy_zero_id='separated-zero', qualification=dict(domain=[-10., 10.],
            spatial_steps=[.04, .02], domain_expansion=2., relative_tolerance=.002))
    result = run_vrc_quantum_channels([
        VRCQuantumSector('J0-even', 0., 1., make_surface(), 40.)], **controls)
    n = result['cumulative_reaction_probability']
    exact = exact_probability(energy)
    absolute = float(np.max(abs(n-exact)))
    # Independent adaptive energy integral, including the same finite window.
    reference = np.array([quad(lambda e: float(exact_probability(e))*np.exp(-HC_OVER_KB_CM_K*e/t),
        0., 2400., epsabs=1.e-10, epsrel=1.e-10)[0]*C_CM_S*1.e-20 for t in temperature])
    relative = np.asarray(result['thermal']['rates_cm3_molecule_s'])/reference-1
    sub = float(np.interp(100., energy, n))
    reflection = float(1-np.interp(150., energy, n))
    # Both channels open; exact angular contraction versus separate continuum ODE.
    coupled = make_surface(anisotropy=.4, channels=2)
    x = np.linspace(-12., 12., 2401)
    e2 = np.array([220., 260., 330., 500., 800.])
    numerical = coupled_channel_transmission(x, coupled.evaluate(x), e2, kinetic_coefficient_cm=40.)
    ode = np.array([independent_coupled_ode(e) for e in e2])
    coupled_error = float(np.max(abs(numerical['cumulative_reaction_probability']-ode)))
    evidence = result['sectors'][0]['qualification']
    beta = HC_OVER_KB_CM_K/temperature
    classical = C_CM_S*1.e-20*(np.exp(-beta*120.)-np.exp(-beta*2400.))/beta
    wigner = 1+(beta*2*np.sqrt(40.*120.))**2/24
    summary = dict(schema='matrix.vrc.quantum_validation.v1', host=host,
        implementation_sha256=identity,
        model='120 cm-1 symmetric Eckart barrier, radial kinetic coefficient 40 cm-1',
        maximum_transmission_absolute_error=absolute,
        temperatures_K=temperature.tolist(), thermal_relative_errors=relative.tolist(),
        numerical_rates_cm3_molecule_s=result['thermal']['rates_cm3_molecule_s'].tolist(),
        exact_finite_window_rates_cm3_molecule_s=reference.tolist(),
        exact_quantum_over_classical=(reference/classical).tolist(),
        wigner_factors_reference_only=wigner.tolist(),
        wigner_rate_relative_errors=(classical*wigner/reference-1).tolist(),
        below_barrier_transmission_at_100_cm=sub, above_barrier_reflection_at_150_cm=reflection,
        maximum_flux_conservation_error=evidence['extended_domain_run']['maximum_flux_error'],
        numerical_operator_qualified=result['numerical_operator_qualified'],
        energy_window_cm=[0., 2400.], finite_window=True,
        high_energy_relative_unitarity_bound=evidence['high_energy_relative_unitarity_bound'].tolist(),
        coupled_continuum_energies_cm=e2.tolist(), coupled_continuum_crp=ode.tolist(),
        maximum_coupled_continuum_absolute_error=coupled_error,
        new_electronic_calls=0, molecular_rate_qualified=False,
        qualified=bool(result['numerical_operator_qualified'] and absolute < .001
            and np.max(abs(relative)) < .002 and coupled_error < .001
            and sub > 0 and reflection > 0))
    save(target, summary)
    np.savez_compressed(output/'transmission.npz', energies_cm=energy, numerical=n,
                        exact=exact, coupled_energies_cm=e2,
                        coupled_numerical=numerical['cumulative_reaction_probability'], coupled_exact=ode)
    print(json.dumps(summary, indent=2))
    if not summary['qualified']:
        raise RuntimeError('VRC quantum validation did not meet declared tolerances')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(parser.parse_args().output)
