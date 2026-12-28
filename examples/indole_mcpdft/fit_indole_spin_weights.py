"""Empirical indole-only calibration explicitly requested after diagnostic scans.

Two vertical DFT/MRCI targets, two independent correlation weights, fixed
25% exchange. No claim of nonempirical derivation or predictive validation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

EV = 27.211386245981


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(energies):
    excitation = (energies[1:]-energies[0])*EV
    return dict(energies_hartree=energies.tolist(), Lb_ev=float(excitation[0]),
                La_ev=float(excitation[1]), gap_ev=float(excitation[1]-excitation[0]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('scan', type=Path)
    p.add_argument('targets', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    assert platform.system() == 'Darwin'
    assert subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip() == 'Mac15,14'
    scan = json.loads(args.scan.read_text())
    assert scan['request']['exchange_fraction'] == .25
    target_record = json.loads(args.targets.read_text())
    target = np.array([target_record['Lb_ev'], target_record['La_ev']])
    results = []
    for correlation in ['PBE', 'LYP']:
        for family in ['complementary_hybrid_weights', 'whole_correlation_channels', 'CAS_cumulant_only']:
            base_weight = .25 if family == 'complementary_hybrid_weights' else 1.
            step = .25 if family == 'complementary_hybrid_weights' else .5

            def row(ss, os):
                return next(r for r in scan['rows'] if r['family']==family
                            and r['correlation']==correlation
                            and r['parallel_factor']==ss and r['antiparallel_factor']==os)

            baseline = row(base_weight, base_weight)
            base_energies = np.array(baseline['energies_hartree'])
            energy_slopes = np.stack([
                (np.array(row(base_weight+step, base_weight)['energies_hartree'])-base_energies)/step,
                (np.array(row(base_weight, base_weight+step)['energies_hartree'])-base_energies)/step], axis=1)
            response = (energy_slopes[1:]-energy_slopes[0])*EV
            base_gaps = np.array([baseline['Lb_ev'], baseline['La_ev']])
            assert np.linalg.matrix_rank(response) == 2
            weights = base_weight+np.linalg.solve(response, target-base_gaps)
            energies = base_energies+energy_slopes@(weights-base_weight)
            fit = summarize(energies)
            np.testing.assert_allclose([fit['Lb_ev'], fit['La_ev']], target, rtol=0, atol=1e-8)
            # Reconstruct a point not used to obtain slopes: tests linear model.
            check = row(0., 0.)
            np.testing.assert_allclose(base_energies+energy_slopes@np.array([-base_weight,-base_weight]),
                                       check['energies_hartree'], rtol=0, atol=1e-9)
            inverse = np.linalg.inv(response)
            # Deterministic target-perturbation sensitivity, not an uncertainty CI.
            half_width = .01*np.sum(abs(inverse), axis=1)
            fixed_ss = base_gaps-response[:,0]*base_weight
            zero_parallel_os = base_weight+float(response[:,1]@(target-fixed_ss)/(response[:,1]@response[:,1]))
            zero_parallel_energies = base_energies+energy_slopes@np.array([-base_weight,zero_parallel_os-base_weight])
            zero_summary = summarize(zero_parallel_energies)
            zero_residual = np.array([zero_summary['Lb_ev'],zero_summary['La_ev']])-target
            results.append(dict(correlation=correlation, family=family,
                                parallel_weight=float(weights[0]), antiparallel_weight=float(weights[1]),
                                calibrated=fit, response_ev_per_weight=response.tolist(),
                                response_condition_number=float(np.linalg.cond(response)),
                                target_independent_plus_minus_0p01_ev_weight_half_width=half_width.tolist(),
                                target_perturbation_interpretation='Sensitivity only: each target may shift independently by 0.01 eV; no statistical uncertainty is assumed.',
                                complementary_PBE_or_LYP_weights=(1-weights).tolist() if family=='complementary_hybrid_weights' else None,
                                weights_in_zero_one_interval=bool(np.all((weights>=0)&(weights<=1))),
                                zero_parallel_fit=dict(antiparallel_weight=zero_parallel_os,
                                                       channel_deletion='complete stated model channel' if family=='whole_correlation_channels' else 'CAS parallel cumulant; on-top parallel term is retained unless LYP',
                                                       prediction=zero_summary,
                                                       residual_ev=zero_residual.tolist(),
                                                       rms_ev=float(np.sqrt(np.mean(zero_residual**2))))))
    result = dict(host=platform.node(), driver_sha256=sha(Path(__file__)),
                  scan_sha256=sha(args.scan), target_sha256=sha(args.targets), targets=target_record,
                  fixed_exchange_fraction=.25, fitted_observations=2, fitted_parameters=2,
                  residual_degrees_of_freedom=0, fitted_results=results,
                  status='Empirical indole-only pilot calibration requested by the user; exact interpolation is not predictive validation.',
                  limitation='All targets are vertical theoretical values. Their published geometry differs from the frozen pilot geometry, so fitted weights can absorb geometry as well as model error. Spin conventions remain those of the exploratory model; no AC justification, transferability, derivatives, CMS/L-PDFT Hamiltonian or active-space dependence is established.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        assert json.loads(args.output.read_text()) == result
    else:
        args.output.write_text(json.dumps(result, indent=2))
    for row in results:
        if row['family']=='complementary_hybrid_weights':
            print(json.dumps(row, indent=2))


if __name__ == '__main__':
    main()
