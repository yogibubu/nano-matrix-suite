"""Render the saved numerical reports without executing numerical work."""
import json
from pathlib import Path


def table(title,headers,rows):
    lines=['.. list-table:: '+title,'   :header-rows: 1','']
    for row in [headers,*rows]:
        lines.extend(('   * - ' if i==0 else '     - ')+str(value) for i,value in enumerate(row))
    return lines+['']


def main():
    root=Path(__file__).resolve().parents[2]
    folder=root/'docs/reports/chemical_master_equation_20261101'
    read=lambda name:json.loads((folder/name).read_text())
    core=read('core.json');tumme=read('performance_tumme.json');parallel=read('performance_parallel.json');mess=read('mess.json')
    inventory=read('reference_keyword_inventory.json')
    lines=['Chemical master-equation qualification','======================================','',
        'All numerical work was performed on the verified Mac Studio. Source hashes',
        'identify the tested implementation; separate JSON reports preserve inputs,',
        'reference source/executable identities, numerical libraries and raw timings.','',
        f"{core['tests']['tests']} tests passed with no failures, errors or skips.",
        'The tests cover conservation, detailed balance, CRP normalization, bath',
        'models, stiff populations, product channels, canonical normalization,',
        'parallel execution, numerical failure handling and existing kinetics APIs.','',
        'MESS comparison','---------------','',
        'Original MESS sources, revision '+mess['reference']['revision']+'.',
        'Repository: https://github.com/Auto-Mech/MESS. An isolated external build',
        'description supplies macOS dependencies; the scientific source is unmodified.',
        'Its 64-bit BLAS/LAPACK integer contract is linked to ILP64 OpenBLAS with',
        'external symbol aliases. A real Cholesky/LU ABI probe verifies eight-byte',
        'integer outputs and the numerical solution before any comparison.','',
        'Analytic well DOS and transition-state state counts are supplied to MESS',
        'as native tables. Our independent assembly uses the same energy grains,',
        'DOS, CRP, default pair-normalized exponential collisions and frequencies.',
        'The reference legacy unit constants are read from its source and mapped',
        'explicitly. Canonical well normalization is computed from analytic DOS',
        'integrals. Neither mapping is fitted to calculated or reference rates.','',
        'Matrices are checked against MESS native full-precision kinetic output.',
        'Interwell and individual product coefficients are compared to its native',
        'rate tables. A separate adapter invokes its original full-spectrum',
        'eigensolver without matrix input/output inside the timer.','']
    lines+=table('MESS rate and kinetic-matrix agreement',
        ['Wells','Total states','T (K)','p (bar)','Matrix relative difference','Rate relative difference'],
        [[r['wells'],r['states'],int(r['temperature_K']),f"{r['pressure_bar']:.0e}",
          f"{r['kinetic_matrix_maximum_relative_difference']:.3g}",f"{r['maximum_rate_relative_difference']:.3g}"] for r in mess['rows']])
    lines+=['Our timings include state/operator construction and the checked complete',
        'chemical reduction. MESS process timings include startup, native table',
        'input and standard reports, with kinetic-matrix export disabled.',
        'MESS core CPU timings are from its original direct-method timer.',
        'The full-spectrum adapter gives a separate elapsed eigensolver time.',
        'These timing scopes remain distinct; process speedups are not pure solver',
        'speedups. One numerical thread is used for each implementation.','']
    lines+=table('MESS timing scopes at 300 K (median seconds)',
        ['Wells','States','Ours, construction + reduction','MESS core CPU','MESS spectrum only','MESS process'],
        [[r['wells'],r['states'],f"{r['ours_median_s']:.6f}",f"{r['mess_core_cpu_median_s']:.6f}",
          f"{r['mess_spectrum']['median_s']:.6f}",f"{r['mess_process_median_s']:.6f}"]
         for r in mess['rows'] if r['temperature_K']==300])
    lines+=['For the smallest cases the MESS core is faster than our full construction',
        'and reduction. The measured advantage grows with state count; optimizing',
        'small-problem overhead remains part of the performance work.','',
        'TUMME comparison','----------------','',
        'TUMME 2023, unmodified release DOI 10.5281/zenodo.7943284. Identical supplied',
        'finite-grain coefficients and one numerical thread each. Three repetitions',
        'follow a warm-up, alternating execution order. Reference kernel assembly',
        'is excluded; our operator construction is included.','']
    lines+=table('TUMME chemical-mode solution timings',
        ['Wells','Total states','Ours (s)','TUMME (s)','Speedup'],
        [[r['wells'],r['states'],f"{r['ours_median_s']:.6f}",f"{r['tumme_median_s']:.6f}",f"{r['speedup']:.2f}"] for r in tumme['rows']])
    lines += [f"Maximum relative decay-rate difference: {max(r['decay_relative_difference'] for r in tumme['rows']):.3g}.",'',
        'Parallel pressure-grid execution','--------------------------------','',
        '48 temperatures, 24 pressures and 1024 states. Complete calls include',
        'startup, transfer, construction, checks and result collection. All',
        'parallel rate outputs are identical to the serial output.','']
    lines+=table('End-to-end pressure-grid timings',['Processes','Wall time (s)','Speedup'],
        [[r['workers'],f"{r['wall_s']:.3f}",f"{r['speedup']:.2f}"] for r in parallel['rows']])
    low=read('mess_low_eigenvalue.json')
    lines+=['Other native MESS algorithms','----------------------------','',
        'Six cases compare the native MESS low-eigenvalue rate tables with our',
        'zero-frequency elimination. The raw approximation is compared even',
        'where its full-state modal residual rejects it as a qualified reduced',
        'model. Rejected phenomenological matrices are not released by the API.','']
    lines+=table('Low-eigenvalue agreement and optional first resolvent moment',
        ['Wells','States','T (K)','Rate relative difference','Zero-order modal residual','First-moment modal residual','Zero-order qualified','First-moment qualified'],
        [[r['wells'],r['states'],int(r['temperature_K']),f"{r['maximum_reference_rate_relative_difference']:.3g}",
          f"{r['zero_frequency_modal_residual']:.3g}",f"{r['first_moment_modal_residual']:.3g}",
          r['zero_frequency_qualified'],r['first_moment_qualified']] for r in low['rows']])
    for filename,title in [('mess_mixture.json','Joint multi-exponential normalization'),
                           ('mess_recursive.json','Explicit nontruncating downward recursion'),
                           ('mess_recursive_up.json','Upward-functional recursion')]:
        evidence=read(filename)
        lines+=table(title,['Wells','States','T (K)','Matrix relative difference','Rate relative difference'],
            [[r['wells'],r['states'],int(r['temperature_K']),f"{r['matrix_relative_difference']:.3g}",
              f"{r['rate_relative_difference']:.3g}"] for r in evidence['rows']])
    collisions=read('tumme_collision_models.json')
    exports=read('cantera_exports.json')
    lines+=['Additional independent reference checks','----------------------------------------','',
        f"Nine original TUMME energy-dependent collision matrices: maximum absolute difference {max(r['maximum_matrix_absolute_difference'] for r in collisions['energy_dependent_rows']):.3g}.",
        'Eight reduced-temperature cases also compare the original TUMME collision integral.',
        f"Cantera {exports['reference']['version']} independently evaluates 99 T,p points per exported representation:",
        f"PLOG relative difference {exports['plog_relative_difference']:.3g}; Chebyshev {exports['chebyshev_relative_difference']:.3g}.",
        'These checks evaluate exported numerical records with explicit unit conversion;',
        'they do not certify importing an entire external thermochemical mechanism.','']
    distributed=read('distributed.json')
    lines+=['Shared dynamics, restart and extended precision','-----------------------------------------------','',
        'The core tests now include the actual resident TRINITY radiative cascade,',
        'thermal Einstein balance, nonthermal photons, constant concentration',
        'reservoirs, resolved product counters and actual Miller SCTST output',
        'followed by the resident LAM/rotational spectral convolution. Finite-time',
        'bound population remains separate from eventual stabilization.','',
        'Positive inverse Laplace bin integrals are checked by independent analytic',
        'canonical reconstruction, including fractional exponents, DOS holes and',
        'logarithmic recovery beyond normalized-DOS floating-point underflow.',
        'Original-coefficient precision tests use independent Decimal solutions',
        'at requested 53/113/237 bits and transfer/loss scales through 10^60.','',
        'MPI 4.1.6 and mpi4py '+distributed['mpi4py']+' ran real two/four-rank cases',
        'on the same verified Mac Studio. The first MPI run computes all eight',
        'conditions; the next changes rank count and reuses the saved conditions.',
        'Rows equal the serial results. Failed-rank error handling is also tested.',
        'A multiple-physical-host deployment remains separate.','']
    lines+=table('Native MPI condition execution',['Ranks','Conditions','Cold computation','Rows identical','Completed checkpoints unchanged','Wall (s)'],
        [[r['ranks'],r['rows'],r['cold_computation'],r['rows_identical'],r['checkpoints_unchanged'],
          f"{r['complete_wall_s']:.3f}"] for r in distributed['rows']])
    lines+=['Coverage and remaining qualification','------------------------------------','',
        f"The source inventory lists {inventory['counts']['MESS']} MESS and {inventory['counts']['TUMME2023']} TUMME input declarations.",
        'These declarations are a semantic-review index, not independent scientific',
        'functions or completed acceptance tests. Full functional parity is not',
        'certified by this report. The acceptance contract and owner/dependency',
        'review are in docs/specifications/master_equation_reference_coverage.rst.','',
        'These are synthetic numerical benchmarks. Molecular accuracy, capture',
        'surfaces, statistical state inventories and pressure-dependent molecular',
        'rates require their own qualified inputs and comparisons.','',
        'Reproduction','------------','',
        'benchmarks/master_equation/build_mess_reference.py, compare_mess.py,',
        'compare_tumme.py, benchmark_tumme.py, benchmark_parallel.py,',
        'qualify_core.py, compare_mess_low_eigenvalue.py, compare_mess_mixture.py,',
        'compare_mess_recursive.py, compare_mess_recursive_up.py,',
        'qualify_distributed.py and audit_reference_coverage.py run on the remote host.',
        'qualify_release.py runs qualification stages sequentially, so benchmark',
        'timers do not compete with other stages of this qualification.',
        'summarize_qualification.py only reads the saved JSON evidence.','']
    (folder/'README.rst').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
