"""Reproduce the archived NH2 + HBr thermal two-stage model with shared owners.

This is a thermal one-population reference, not an E,J-resolved pressure model
or an anisotropic VRC result. No electronic data or fitted rate is introduced.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from scipy.constants import atomic_mass
from matrix_kinetics.master_equation.capture import inverse_power_capture, isotropic_capture
from matrix_kinetics.master_equation.network import MasterEquationBuilder
from matrix_kinetics.master_equation.states import StateMeasure


def compare(source):
    spec = importlib.util.spec_from_file_location("nh3br_published_model", source / "dos_pasos.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    c6, london, induction = model.C6_SI()
    mass = model.species['NH2']['m'] * model.species['HBr']['m'] / (model.species['NH2']['m'] + model.species['HBr']['m'])
    published = json.loads((source / 'twostep_v3.json').read_text())
    rows = []
    for name, cp, ts in [('v3 (PES de este trabajo)', -3.698, -2.636),
                         ('CCSD(T)/CBS +ZPE', -3.51, -2.07)]:
        for text_temperature, reference in published[name].items():
            T = float(text_temperature)
            inv_trans = 1 / model.qtrans_per_vol(mass, T)
            equilibrium = model.Q(model.species['CP'], T) / (model.Q(model.species['NH2'], T) * model.Q(model.species['HBr'], T)) * inv_trans * math.exp(-cp / (model.R_kcal*T)) * 1e6
            inner = model.kB*T/model.h * model.Q(model.species['TS'], T)/model.Q(model.species['CP'], T) * math.exp(-(ts-cp)/(model.R_kcal*T))
            capture = inverse_power_capture(T, mass, c6 * 1e60, 6)
            back = capture/equilibrium
            state = StateMeasure('CP', np.array([0.]), np.array([1.]), np.array([0.]), 'thermal CP population', ('thermal-population',))
            builder = MasterEquationBuilder((state,), T)
            builder.add_sink('CP', 'return', np.array([back]))
            builder.add_sink('CP', 'products', np.array([inner]))
            result = builder.build().stationary(np.array([capture]))
            effective = result.sink_flux['products']
            closed_form = capture*inner/(back+inner)
            rows.append(dict(energetics=name, temperature_K=T, capture_cm3_molecule_s=capture,
                equilibrium_cm3=equilibrium, inner_s1=inner, return_s1=back,
                product_cm3_molecule_s=effective, equilibrium_limit_cm3_molecule_s=equilibrium*inner,
                branching_probability=inner/(back+inner), population_residual=result.relative_residual,
                closed_form_relative_error=abs(effective/closed_form-1),
                source_capture_relative_error=abs(capture/reference['k_cap']-1),
                source_product_relative_error=abs(effective/reference['k_2step']-1)))
    radial_checks = []
    for T in (200., 298., 1000., 2000.):
        exact = inverse_power_capture(T, mass, c6*1e60, 6)
        values = []
        for nodes in (48, 192):
            numerical = isotropic_capture(T, mass, lambda radius: -c6*1e60/radius**6,
                (0.3, 100.), source='Zenodo 23302402 London+Debye coefficient', energy_nodes=nodes)
            values.append(dict(energy_nodes=nodes, rate_cm3_molecule_s=numerical.rate_cm3_molecule_s,
                relative_exact_error=abs(numerical.rate_cm3_molecule_s/exact-1)))
        radial_checks.append(dict(temperature_K=T, quadrature=values))
    return dict(radial_checks=radial_checks, source_atomic_mass_kg=model.amu,
        owner_atomic_mass_kg=float(atomic_mass), model='published isotropic -C6/R6 capture and thermal CP steady state',
        paper_doi='10.1021/acs.jpca.6c06491', archive_doi='10.5281/zenodo.23302402',
        pressure_resolved=False, orientation_resolved=False,
        london_eV_angstrom6=london, induction_eV_angstrom6=induction,
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},
        rows=rows, maximum_source_product_relative_error=max(r['source_product_relative_error'] for r in rows),
        maximum_closed_form_relative_error=max(r['closed_form_relative_error'] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    # Published and current SI atomic-mass constants differ at 1e-9 relative.
    assert result['maximum_source_product_relative_error'] < 1e-9
    assert max(r['quadrature'][-1]['relative_exact_error'] for r in result['radial_checks']) < 1e-4
    assert result['maximum_closed_form_relative_error'] < 1e-12
    print(json.dumps({k:v for k,v in result.items() if k.startswith('maximum_')}))
