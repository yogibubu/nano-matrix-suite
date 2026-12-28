"""External E,J verification against unmodified ME2D public molecular cases.

All numerical work is restricted to verified Mac Studio. Upstream RRKM data
are deliberately shared: this tests collision assembly and ME solution, not
an independent force field or independent molecular statistical mechanics.
Each finished case is checkpointed; reruns preserve completed results.
"""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import subprocess
import sys
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_text(value):
    """Keep unqualified (infinite) residuals as null in portable JSON."""
    import math
    def finite(item):
        if isinstance(item, dict):
            return {key: finite(val) for key, val in item.items()}
        if isinstance(item, list):
            return [finite(val) for val in item]
        if isinstance(item, float) and not math.isfinite(item):
            return None
        return item
    return json.dumps(finite(value), indent=2, allow_nan=False)+'\n'


def independent_probability(me, kT):
    """Literal pair formula and descending normalization; no upstream calls."""
    import numpy as np
    logpi = np.log(me.rhoa) - me.Ea/kT
    i, j = np.triu_indices(me.nsiz)
    f = np.exp(-np.abs((me.ea[i]-me.ea[j])*me.ainv_ea[j])**me.y_e
               -np.abs((me.Ja[i]-me.Ja[j])*me.ainv_Ja[j])**me.y_J)
    raw = np.zeros((me.nsiz, me.nsiz))
    raw[i, j] = f*np.exp((logpi[i]-logpi[j])/2)
    raw[j, i] = f*np.exp((logpi[j]-logpi[i])/2)
    normalizer = np.empty(me.nsiz)
    for col in range(me.nsiz-1, -1, -1):
        normalizer[col] = (1-raw[col+1:, col]@normalizer[col+1:])/raw[:col+1, col].sum()
    if np.min(normalizer) < 0:
        raise FloatingPointError('Native model normalization would be nonpositive')
    raw *= normalizer[np.maximum.outer(np.arange(me.nsiz), np.arange(me.nsiz))]
    return raw


def native_probability(me, kT):
    import numpy as np
    function = me.lib.me2d_probability
    vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C')
    function.argtypes = [ctypes.c_longlong, vector, vector, vector, vector,
                        ctypes.c_double, ctypes.c_double, ctypes.c_double,
                        vector, vector, vector]
    function.restype = ctypes.c_int
    values = np.empty(me.nsiz*me.nsiz)
    status = function(me.nsiz, me.Ea, me.ea, me.Ja, me.rhoa, kT,
                      me.y_e, me.y_J, me.ainv_ea, me.ainv_Ja, values)
    if status:
        raise RuntimeError('Native probability assembly failed: '+str(status))
    return values.reshape((me.nsiz, me.nsiz))


def prepare(root, system, step):
    """Keep original molecular parameters and barriers, change only ME grain."""
    from me2d import rrkmEJ
    script = root/'external-me2d/examples'/system/(system+'_1_rrkm.py')
    values = {}
    prefix = script.read_text().split('# rho(E)')[0]
    exec(compile(prefix, str(script), 'exec'), values)
    folder = root/'qualification/me2d/data'
    folder.mkdir(parents=True, exist_ok=True)
    output = folder/f'{system}_dE{step}.dat'
    if not output.exists():
        temporary = output.with_suffix('.partial')
        if system == 'chf3':
            args = (values['reactant'], [values['ts']], [values['E0']],
                    [values['deltaH0']], [values['rotB2Dprod']])
        else:
            args = (values['nc3h7'], [values['ts_cc'], values['ts_ch']],
                    [values['E0_cc'], values['E0_ch']],
                    [values['deltaH0_cc'], values['deltaH0_ch']],
                    [values['rotB2Dprod_cc'], values['rotB2Dprod_ch']])
        rrkmEJ(55000, step, 260, *args, outf=str(temporary), verbose=False)
        temporary.replace(output)
    return output


def run_case(root, system, step, dj, temperature, pressure, previous=None):
    import numpy as np
    from me2d import ME2D, constants
    from matrix_kinetics.master_equation import StateMeasure, MasterEquationBuilder, BathCoupledEquation
    from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K
    source = prepare(root, system, step)
    me = ME2D.read_from(str(source), dJ=dj, maxE=50000,
                       maxJ=250 if system == 'chf3' else 200)
    if system == 'chf3':
        z = 7.94e-10*(temperature/1000)**.18
        ae = lambda E, J: 8.03*(temperature/1000) + J*.212*(temperature/1000)**.6
        aj = 8.90*(temperature/1000)**.5
    else:
        z = 1.07e-9
        ae = lambda E, J: 22.8+J*.254
        aj = 9.91
    me.set_params(z, .5, 1., ae, aj)
    kT = temperature/constants.cm2k
    native_p = native_probability(me, kT)
    start = time.perf_counter()
    probability = independent_probability(me, kT)
    assembly_s = time.perf_counter()-start
    defect = float(np.max(np.abs(probability-native_p)))
    if defect > 2e-12:
        raise AssertionError(('Independent/native kernel difference', defect))
    # Legacy unit constants differ slightly; match beta E exactly, without a fit.
    internal_T = temperature*HC_OVER_KB_CM_K/constants.cm2k
    states = StateMeasure(system, me.Ea, np.full(me.nsiz, step),
        np.log(me.rhoa*step), 'upstream rovibronic ground', ('rovibrational',), me.Ja)
    frequency = z*pressure*.1/constants.kb/temperature
    i, j = np.triu_indices(me.nsiz, 1)
    start = time.perf_counter()
    builder = MasterEquationBuilder([states], internal_T)
    builder.add_thermal_pairs(system, i, j, probability[i, j]*frequency)
    for ch, rates in enumerate(me.kchl):
        builder.add_sink(system, 'P'+str(ch+1), rates)
    equation = builder.build()
    builder_s = time.perf_counter()-start
    del native_p, probability
    # Reuse the resident CSE implementation, including its validity checks.
    model = BathCoupledEquation(equation, [])
    start = time.perf_counter()
    reduction = (model.chemical_modes(maximum_iterations=500)
                 if previous is None and step == 500 else None)
    solve_s = time.perf_counter()-start
    start = time.perf_counter()
    native = (me.solve(temperature, pressure, solver='InvIter,cho,rtol=1e-10,rtol_norm=1e-9,maxit=500',
        bandpcrit=None, nthreads=1, maxmemGB=2.) if previous is None else
        (previous['native_total_s1'], previous['native_channels_s1']))
    native_s = time.perf_counter()-start
    row = dict(system=system, step_cm=step, J_step=dj, states=me.nsiz,
        temperature_K=temperature, pressure_bar=pressure,
        probability_max_absolute_difference=defect,
        native_total_s1=float(native[0]), native_channels_s1=list(map(float, native[1])),
        source_data_sha256=digest(source), kernel_assembly_s=assembly_s,
        shared_builder_s=builder_s, ours_CSE_s=solve_s, native_build_and_solve_s=native_s,
        CSE_valid=bool(reduction.valid) if reduction else False,
        CSE_reason=reduction.reason if reduction else 'Not repeated after coarse-grid iteration failure',
        CSE_eigen_residual=float(reduction.eigen_residual) if reduction else None,
        timescale_separation=float(reduction.separation_ratio) if reduction else None,
        diagnostics=equation.diagnostics())
    if previous:
        row.update(previous)
    if reduction is not None and reduction.valid:
        channels = [float(reduction.product_rates_s1['P'+str(ch+1)][0]) for ch in range(me.nchan)]
        actual = float(-reduction.rates_s1[0, 0])
        row.update(ours_total_s1=actual, ours_channels_s1=channels,
            total_relative_difference=actual/native[0]-1,
            channel_relative_differences=(np.array(channels)/native[1]-1).tolist(),
            branching_max_absolute_difference=float(np.max(abs(np.array(channels)/sum(channels)
                                                                -np.array(native[1])/native[0]))))
    source_population = me.hpl(temperature)[2]
    start = time.perf_counter()
    stationary = equation.stationary(source_population)
    stationary_s = time.perf_counter()-start
    stationary_channels = np.array(list(stationary.sink_flux.values()))/stationary.population.sum()
    start = time.perf_counter()
    native_stationary = me.solve(temperature, pressure, solver='LinEq,cho',
        gguess=source_population, bandpcrit=None, nthreads=1, maxmemGB=2.)
    native_stationary_s = time.perf_counter()-start
    stationary_difference = float(np.max(abs(stationary_channels/native_stationary[1]-1)))
    population_difference = float(np.linalg.norm(stationary.population/stationary.population.sum()
                                                -native_stationary[2], 1))
    row.update(stationary_ours_channels_s1=stationary_channels.tolist(),
        stationary_native_channels_s1=list(map(float, native_stationary[1])),
        stationary_channel_max_relative_difference=stationary_difference,
        stationary_population_L1_difference=population_difference,
        stationary_relative_residual=float(stationary.relative_residual),
        stationary_flux_closure=float(abs(sum(stationary.sink_flux.values())-1)),
        stationary_ours_s=stationary_s, stationary_native_build_and_solve_s=native_stationary_s)
    if stationary_difference > 2e-6 or population_difference > 2e-6:
        raise AssertionError(('External stationary solution disagreement', row))
    from matrix_kinetics.master_equation.reductions import low_eigenvalue_reduction
    start = time.perf_counter()
    try:
        projected = low_eigenvalue_reduction(model, order=1, rtol=1e-9, maximum_iterations=100,
                                            approximation_tolerance=.01)
        projected_channels = [float(projected.product_rates_s1['P'+str(ch+1)][0])
                              for ch in range(me.nchan)] if projected.valid else None
        row.update(projected_valid=bool(projected.valid),
            projected_eigen_residual=float(projected.eigen_residual),
            projected_total_s1=float(-projected.eigenvalues_s1[0]),
            projected_total_relative_difference=float(-projected.eigenvalues_s1[0]/native[0]-1),
            projected_channels_s1=projected_channels,
            projected_branching_max_absolute_difference=(float(np.max(abs(np.array(projected_channels)
                /sum(projected_channels)-np.array(native[1])/native[0]))) if projected_channels else None))
    except FloatingPointError as failure:
        row.update(projected_valid=False, projected_failure=str(failure))
    row['projected_s'] = time.perf_counter()-start
    row['comparison_version'] = 2
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    host = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
    if host != 'Mac Studio di Vincenzo':
        raise SystemExit('Verified Mac Studio required')
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root/'external-me2d'), str(root/'packages/matrix-kinetics/src')]
    from threadpoolctl import threadpool_limits
    folder = root/'qualification/me2d'
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    grids = [(500, 40)] if args.quick else [(500, 40), (250, 40), (250, 20)]
    with threadpool_limits(limits=1):
        for system, temperatures in [('chf3', [1500., 2000.]), ('nc3h7', [1000.])]:
            for step, dj in grids:
                for temperature in temperatures:
                    for pressure in ([1.] if args.quick else [.1, 1., 10., 100.]):
                        key = f'{system}_dE{step}_dJ{dj}_T{temperature:g}_p{pressure:g}'
                        checkpoint = folder/(key+'.json')
                        if checkpoint.exists():
                            row = json.loads(checkpoint.read_text())
                            if row.get('comparison_version') != 2:
                                row = run_case(root, system, step, dj, temperature, pressure, previous=row)
                                checkpoint.write_text(json_text(row))
                        else:
                            print('Starting '+key, flush=True)
                            row = run_case(root, system, step, dj, temperature, pressure)
                            checkpoint.write_text(json_text(row))
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        report = dict(host=host, identity=json.loads((folder/'identity.json').read_text()),
                            driver_sha256=digest(__file__), rows=rows,
                            implementation_sha256={p.name: digest(p) for p in
                                (root/'packages/matrix-kinetics/src/matrix_kinetics/master_equation').glob('*.py')},
                            scope='Public molecular parameters and shared native RRKM E,J inputs; independent collision assembly; resident CSE versus native inverse iteration. Dense kernels, no transfer-tail truncation. These are solver checks, not validation of molecular inputs. Coarser grids than the upstream printed examples are declared explicitly.')
                        (folder/'comparison.json').write_text(json_text(report))


if __name__ == '__main__':
    main()
