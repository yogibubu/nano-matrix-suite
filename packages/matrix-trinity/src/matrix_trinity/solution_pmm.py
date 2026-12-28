"""Finite-model, operator-consistent PMM spectra about anharmonic references.

This adapter consumes completed owner Hamiltonians, never acquires electronic
points or changes force constants. Curvilinear kinetic and property transport
belong to the producer. The perturbation is already expressed in that SAME
retained basis, not a Cartesian Hessian silently interpreted as an operator.
"""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np

from .hdc_hamiltonian import hdc_transition_spectrum, sam_thermal_populations

REFERENCE_SCHEMA = "matrix.trinity.solution_reference.v1"


def complex_array(value):
    if isinstance(value, dict):
        if set(value) != {"real", "imag"}:
            raise ValueError("complex data require real and imag arrays")
        real, imag = np.asarray(value["real"], float), np.asarray(value["imag"], float)
        if real.shape != imag.shape:
            raise ValueError("real and imaginary shapes differ")
        result = real + 1j * imag
    else:
        result = np.asarray(value, complex)
    if not np.all(np.isfinite(result)):
        raise ValueError("operator values must be finite")
    return result


def encode_complex(value):
    array = np.asarray(value, complex)
    return {"real": array.real.tolist(), "imag": array.imag.tolist()}


def _quadratic_form(contraction, size):
    """Polarization identity for the existing owner's Hermitian quadratic form."""
    basis = np.eye(size, dtype=complex)
    diagonal = np.array([contraction(v) for v in basis])
    form = np.diag(diagonal).astype(complex)
    for i in range(size):
        for j in range(i+1, size):
            real = (contraction(basis[i]+basis[j])-diagonal[i]-diagonal[j])/2
            imag = -(contraction(basis[i]+1j*basis[j])-diagonal[i]-diagonal[j])/2
            form[i, j] = real+1j*imag
            form[j, i] = real-1j*imag
    return form


def observable_channel(kind, *, laser_wavenumber_cm=None, polarization="total"):
    """Bind IR/VCD/Raman/ROA to existing TRINITY observable conventions.

    IR and VCD retain input atomic-unit line-strength conventions. Raman
    photon cross sections use the existing vacuum 90-degree geometry. ROA
    uses the existing off-resonant SCP(180) activity, not resonance ROA.
    """
    from .chiroptical import vcd_rotatory_strength, roa_scp_backscattering
    if kind == "IR":
        return dict(name=kind, operators=["electric_dipole"], form=encode_complex(np.eye(3)),
                    units="cm^-1 times electric-dipole atomic-unit squared", population_convention="net_absorption",
                    frequency_factor="positive_wavenumber")
    if kind == "VCD":
        form = _quadratic_form(lambda a: float(vcd_rotatory_strength(a[:3], a[3:])), 6)
        return dict(name=kind, operators=["electric_dipole", "magnetic_dipole"], form=encode_complex(form),
                    units="cm^-1 times electric/magnetic input atomic-unit rotatory strength", population_convention="net_absorption",
                    frequency_factor="positive_wavenumber")
    if kind == "Raman":
        from .vibronic_raman import raman_orientation_invariants
        if polarization not in {"total", "parallel", "perpendicular"}:
            raise ValueError("choose total, parallel or perpendicular Raman polarization")
        if laser_wavenumber_cm is None or not np.isfinite(laser_wavenumber_cm) or laser_wavenumber_cm <= 0:
            raise ValueError("Raman needs a positive laser wavenumber")
        def contract(a):
            par, per = raman_orientation_invariants(a.reshape(3, 3))
            return float(par+per if polarization == "total" else par if polarization == "parallel" else per)
        return dict(name="Raman_"+polarization, operators=["polarizability"], form=encode_complex(_quadratic_form(contract, 9)),
                    units="m2/sr vacuum photon-count cross section", population_convention="initial",
                    photon_factor="raman_90deg_vacuum", laser_wavenumber_cm=float(laser_wavenumber_cm))
    if kind == "ROA":
        from matrix_gf.harmonic import CM_PER_HARTREE
        if laser_wavenumber_cm is None or not np.isfinite(laser_wavenumber_cm) or laser_wavenumber_cm <= 0:
            raise ValueError("ROA needs a positive laser wavenumber")
        def contract(a):
            return float(roa_scp_backscattering(a[:9].reshape(3, 3), a[9:18].reshape(3, 3),
                a[18:].reshape(3, 3, 3), incident_frequency_au=laser_wavenumber_cm/CM_PER_HARTREE).roa_activity)
        return dict(name="ROA_SCP180", operators=["polarizability", "optical_rotation", "dipole_quadrupole"],
                    form=encode_complex(_quadratic_form(contract, 45)), units="SCP180 activity in input atomic units",
                    population_convention="initial")
    raise ValueError("unknown observable; electronic/vibronic channels require explicit owner forms and optical prefactors")


def reference_from_owner(result, operators, *, basis_id, coordinate_model,
                         force_field_sha256, kinetic_sha256, producer,
                         environment_id, geometry_id, nuclear_model, motion_partition,
                         thermal_retained_probability=None, thermal_temperature_K=None,
                         final_reference=None):
    """Export existing TRINITY/PDVCI eigenstates and jointly transported operators.

Operators are in the producer's input basis. Selected eigenstates are preserved;
no new variational space, energy shift or reorthogonalization is introduced.
"""
    energies = np.asarray(result.energies_cm, float)
    vectors = np.asarray(result.eigenvectors, complex)
    if (energies.ndim != 1 or vectors.ndim != 2 or vectors.shape[1] != len(energies)
            or not len(energies) or not np.all(np.isfinite(energies))
            or not np.all(np.isfinite(vectors))
            or not np.allclose(vectors.conj().T @ vectors, np.eye(len(energies)), atol=1e-9, rtol=0)):
        raise ValueError("owner eigenstates must be finite and orthonormal")
    final_vectors = vectors
    if final_reference is not None:
        # A completed final-surface export is in its own eigenbasis. The
        # producer supplies cross-surface operators in (final eigen, initial
        # input) order; no harmonic-overlap or basis coincidence is inferred.
        final_h, _, _ = validate_reference(final_reference)
        final_vectors = np.eye(len(final_h))
    output = {}
    for name, value in operators.items():
        operator = complex_array(value)
        if operator.ndim < 2 or operator.shape[:2] != (len(final_vectors), len(vectors)):
            raise ValueError("operator and owner basis differ")
        output[name] = encode_complex(np.einsum("ai,ab...,bj->ij...", final_vectors.conj(), operator, vectors))
    reference = dict(schema=REFERENCE_SCHEMA, basis_id=basis_id,
                     coordinate_model=coordinate_model, force_field_sha256=force_field_sha256,
                     kinetic_sha256=kinetic_sha256, producer=producer,
                     environment_id=environment_id, geometry_id=geometry_id,
                     nuclear_model=nuclear_model, motion_partition=motion_partition,
                     hamiltonian_cm=np.diag(energies).tolist(), operators=output,
                     thermal_retained_probability=thermal_retained_probability,
                     thermal_temperature_K=thermal_temperature_K)
    if final_reference is not None:
        reference["final_surface"] = {key: value for key, value in final_reference.items()
                                      if key not in {"operators", "final_surface", "schema"}}
    validate_reference(reference)
    return reference


def reference_from_pdvci(result, property_operators, *, property_characters=None, **metadata):
    """Export completed selected-PDVCI energies and consistently dressed moments.

    Each named property is a sequence of existing PDVCI ProductOperator
    components. External-state dressing belongs to the existing owner; neither
    its approximate wavefunctions nor bare P-space moments are substituted.
    Cross-surface moments require the owner's separate two-surface exporter.
    """
    from matrix_pdvci import DressedSelectionResult, dressed_transition_matrix
    if not isinstance(result, DressedSelectionResult) or not result.converged:
        raise ValueError("a converged completed selected-PDVCI result is required")
    if "final_reference" in metadata or "nuclear_model" in metadata:
        raise ValueError("this PDVCI adapter exports one completed surface")
    characters = property_characters or {}
    operators = {}
    for name, components in property_operators.items():
        if not components:
            raise ValueError("PDVCI property components cannot be empty")
        labels = characters.get(name, [None] * len(components))
        if len(labels) != len(components):
            raise ValueError("one symmetry character per property component required")
        operators[name] = np.stack([dressed_transition_matrix(operator, result, character=label)
                                   for operator, label in zip(components, labels, strict=True)], axis=-1)
    state = SimpleNamespace(energies_cm=result.energies_cm,
                            eigenvectors=np.eye(len(result.energies_cm)))
    return reference_from_owner(state, operators, nuclear_model="pdvci", **metadata)


def _surface(reference, maximum_states):
    for name in ("basis_id", "force_field_sha256", "kinetic_sha256", "producer",
                 "environment_id", "geometry_id"):
        if not isinstance(reference.get(name), str) or not reference[name].strip():
            raise ValueError(f"missing reference {name}")
    if reference.get("coordinate_model") not in {"rectilinear", "curvilinear"}:
        raise ValueError("declare rectilinear or curvilinear reference coordinates")
    if reference.get("nuclear_model") not in {"gvpt2+dvr", "pdvci"}:
        raise ValueError("choose the GVPT2+DVR or small-space PDVCI model")
    partition = reference["motion_partition"]
    small = partition["small_amplitude_gvpt2"]
    large = partition["large_amplitude_quantum"]
    classical = partition["classical"]
    names = list(small) + list(large) + list(classical)
    if len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("quantum small/large and classical coordinate partitions must be disjoint")
    if any(method not in {"fourier", "dvr"} for method in large.values()):
        raise ValueError("quantum large-amplitude coordinates require Fourier or DVR")
    if not set(partition.get("stretching_modes", ())).issubset(set(small)):
        raise ValueError("stretching coordinates must remain perturbative")
    if reference["nuclear_model"] == "pdvci" and partition.get("variational_policy") != "essential_resonance_block_with_perturbative_external_dressing":
        raise ValueError("PDVCI requires small P and consistently dressed external Q")
    h = complex_array(reference["hamiltonian_cm"])
    if (h.ndim != 2 or h.shape[0] != h.shape[1] or not 0 < len(h) <= maximum_states
            or not np.allclose(h, h.conj().T, atol=1e-10, rtol=0)):
        raise ValueError("bounded Hermitian reference Hamiltonian required")
    return h


def validate_reference(reference, *, maximum_states=256):
    if reference.get("schema") != REFERENCE_SCHEMA:
        raise ValueError("unsupported anharmonic solution reference")
    h = _surface(reference, maximum_states)
    final_h = _surface(reference["final_surface"], maximum_states) if "final_surface" in reference else h
    operators = {name: complex_array(value) for name, value in reference["operators"].items()}
    if not operators or any(value.ndim < 2 or value.shape[:2] != (len(final_h), len(h)) for value in operators.values()):
        raise ValueError("reference operators must share the Hamiltonian basis")
    retained = reference.get("thermal_retained_probability")
    if retained is not None and (not np.isfinite(retained) or not 0 < retained <= 1):
        raise ValueError("thermal retained probability must be in (0,1]")
    if retained is not None and (not np.isfinite(reference.get("thermal_temperature_K", np.nan))
                                  or reference["thermal_temperature_K"] < 0):
        raise ValueError("a retained thermal probability needs its specific temperature")
    return h, operators, final_h


def transition_lines(reference, channel, *, temperature_K, perturbation=None,
                     maximum_states=256):
    """PMM rediagonalization, then the existing two-sided TRINITY contraction.

The channel is an explicit Hermitian bilinear form over named operator
components, in declared units. It may be indefinite (VCD/ROA). No optical
prefactor or absolute cross-section convention is inferred from its name.
"""
    h, operators, final_h = validate_reference(reference, maximum_states=maximum_states)
    if not np.isfinite(temperature_K) or temperature_K < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if perturbation is not None:
        for key in ("basis_id", "environment_id", "geometry_id"):
            if perturbation.get(key) != reference[key]:
                raise ValueError(f"PMM {key} changed; construct a new reference")
        delta = complex_array(perturbation["delta_hamiltonian_cm"])
        if delta.shape != h.shape or not np.allclose(delta, delta.conj().T, atol=1e-10, rtol=0):
            raise ValueError("PMM delta Hamiltonian must be Hermitian in the reference basis")
        h = h + delta
        if "final_surface" in reference:
            if perturbation.get("final_basis_id") != reference["final_surface"]["basis_id"]:
                raise ValueError("PMM final-surface basis changed")
            final_delta = complex_array(perturbation["delta_final_hamiltonian_cm"])
            if (final_delta.shape != final_h.shape or
                    not np.allclose(final_delta, final_delta.conj().T, atol=1e-10, rtol=0)):
                raise ValueError("PMM final Hamiltonian must be Hermitian in its declared basis")
            final_h = final_h + final_delta
        else:
            final_h = h
        for name, value in perturbation.get("delta_operators", {}).items():
            if name not in operators:
                raise ValueError("PMM introduced an operator absent from the reference")
            correction = complex_array(value)
            if correction.shape != operators[name].shape:
                raise ValueError("PMM property correction has a different basis or shape")
            operators[name] = operators[name] + correction
    energies, vectors = np.linalg.eigh(h)
    state = SimpleNamespace(energies_cm=energies, eigenvectors=vectors, basis=np.arange(len(h)))
    final_energies, final_vectors = np.linalg.eigh(final_h)
    final_state = SimpleNamespace(energies_cm=final_energies, eigenvectors=final_vectors,
                                  basis=np.arange(len(final_h)))
    if temperature_K == 0:
        # A degenerate ground manifold has no unique canonical 0 K state.
        if len(energies) > 1 and abs(energies[1] - energies[0]) <= 1e-10:
            raise ValueError("degenerate ground manifold requires explicit thermal treatment")
        populations = np.zeros(len(h)); populations[0] = 1.
    else:
        populations = sam_thermal_populations(state, temperature_K)
    retained = reference.get("thermal_retained_probability")
    if retained is not None:
        if not np.isclose(reference["thermal_temperature_K"], temperature_K, atol=1e-10, rtol=0):
            raise ValueError("thermal retained probability belongs to a different temperature")
        populations = populations * retained
    names = channel["operators"]
    if not names or len(set(names)) != len(names) or any(name not in operators for name in names):
        raise ValueError("channel needs distinct available operators")
    joined = np.concatenate([operators[name].reshape(len(final_h), len(h), -1) for name in names], axis=2)
    form = complex_array(channel["form"])
    count = joined.shape[-1]
    if form.shape != (count, count) or not np.allclose(form, form.conj().T, atol=1e-10, rtol=0):
        raise ValueError("observable form must be Hermitian in the operator component frame")
    if not isinstance(channel.get("units"), str) or not channel["units"].strip():
        raise ValueError("observable units must be declared")
    transitions = hdc_transition_spectrum(state, final_state, joined,
        initial_levels=np.arange(len(h)), initial_populations=populations)
    amplitudes = transitions["amplitudes"]
    strengths = np.einsum("ti,ij,tj->t", amplitudes.conj(), form, amplitudes).real
    if channel.get("frequency_factor"):
        if channel["frequency_factor"] != "positive_wavenumber":
            raise ValueError("unknown absorption frequency convention")
        strengths *= np.maximum(transitions["wavenumbers_cm"], 0.)
    if channel.get("photon_factor"):
        if channel["photon_factor"] != "raman_90deg_vacuum":
            raise ValueError("unknown photon convention")
        from scipy.constants import c, epsilon_0, physical_constants
        laser = float(channel["laser_wavenumber_cm"])
        scattered = np.maximum(laser-transitions["wavenumbers_cm"], 0.)
        polarizability = physical_constants["atomic unit of electric polarizability"][0]
        strengths *= polarizability**2/(16*np.pi**2*epsilon_0**2*c**4)*(2*np.pi*c*100)**4*laser*scattered**3
    ii, ff = transitions["initial_levels"], transitions["final_levels"]
    population = populations[ii]
    convention = channel.get("population_convention", "initial")
    if convention == "net_absorption":
        if "final_surface" in reference:
            raise ValueError("electronic two-surface absorption needs its declared electronic populations, not a same-surface subtraction")
        population = population - populations[ff]
        keep = transitions["wavenumbers_cm"] > 0
    elif convention == "initial":
        keep = np.ones(len(ii), bool) if "final_surface" in reference else ii != ff
    else:
        raise ValueError("population convention must be initial or net_absorption")
    return dict(wavenumbers_cm=transitions["wavenumbers_cm"][keep],
                strengths=strengths[keep] * population[keep], units=channel["units"],
                diagnostics=dict(initial_population_retained=float(populations.sum()),
                    physical_constants="TRINITY CODATA-2010 thermal convention",
                    thermal_scope="finite retained model" if retained is None else "explicit retained probability",
                    infinite_basis_convergence_certified=False,
                    coordinate_model=reference["coordinate_model"], basis_id=reference["basis_id"]))


def line_profile(lines, axis_cm, hwhm_cm):
    """Unit-area Lorentzian rendering; the width is not intermediate-state damping."""
    axis = np.asarray(axis_cm, float)
    if (axis.ndim != 1 or len(axis) < 2 or not np.all(np.isfinite(axis))
            or np.any(np.diff(axis) <= 0) or not np.isfinite(hwhm_cm) or hwhm_cm <= 0):
        raise ValueError("increasing finite spectral axis and positive HWHM required")
    distance = axis[:, None] - np.asarray(lines["wavenumbers_cm"])[None, :]
    return (hwhm_cm / np.pi / (distance**2 + hwhm_cm**2)) @ lines["strengths"]
