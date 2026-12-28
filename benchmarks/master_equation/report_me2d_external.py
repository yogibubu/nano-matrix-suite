"""Summarize completed external checks; plot on verified Mac Studio."""
from pathlib import Path
import csv
import json
import subprocess


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'], text=True).strip() != 'Mac Studio di Vincenzo':
        raise SystemExit('Verified Mac Studio required')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(__file__).resolve().parents[2]
    folder = root/'qualification/me2d'
    report = json.loads((folder/'comparison.json').read_text())
    rows = report['rows']
    if len(rows) != 36:
        raise RuntimeError('The finite 36-case plan is incomplete')
    qualified = [r for r in rows if r.get('projected_valid')]
    summary = dict(cases=len(rows), projected_qualified=len(qualified),
        probability_max_absolute_difference=max(r['probability_max_absolute_difference'] for r in rows),
        stationary_channel_max_relative_difference=max(r['stationary_channel_max_relative_difference'] for r in rows),
        stationary_population_max_L1_difference=max(r['stationary_population_L1_difference'] for r in rows),
        stationary_max_relative_residual=max(r['stationary_relative_residual'] for r in rows),
        stationary_max_flux_closure=max(r['stationary_flux_closure'] for r in rows),
        projected_total_max_relative_difference=max(abs(r['projected_total_relative_difference']) for r in qualified),
        projected_branching_max_absolute_difference=max(r['projected_branching_max_absolute_difference'] for r in qualified),
        largest_state_count=max(r['states'] for r in rows),
        standard_CSE_attempted=sum(r['step_cm']==500 for r in rows),
        standard_CSE_iteration_failures=sum(r['CSE_reason'].startswith('chemical eigensolver') for r in rows),
        standard_CSE_qualified=sum(r['CSE_valid'] for r in rows),
        median_stationary_ours_to_native_time=float(np.median([r['stationary_ours_s']/r['stationary_native_build_and_solve_s'] for r in rows])),
        median_projected_to_native_time=float(np.median([r['projected_s']/r['native_build_and_solve_s'] for r in qualified])))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    keys = ['system','step_cm','J_step','states','temperature_K','pressure_bar',
        'native_total_s1','projected_total_s1','projected_total_relative_difference',
        'stationary_channel_max_relative_difference','projected_branching_max_absolute_difference',
        'projected_valid','stationary_ours_s','stationary_native_build_and_solve_s',
        'projected_s','native_build_and_solve_s']
    with (folder/'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore',lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42})
    fig, axes = plt.subplots(1,2,figsize=(7.1,2.7),layout='constrained')
    for system,T,color,label in [('chf3',1500,'#28618c','CHF$_3$, 1500 K'),
                                ('chf3',2000,'#c57327','CHF$_3$, 2000 K'),
                                ('nc3h7',1000,'#217b70','$n$-C$_3$H$_7$, 1000 K')]:
        select = sorted([r for r in rows if r['system']==system and r['temperature_K']==T
                         and r['step_cm']==250 and r['J_step']==20],key=lambda r:r['pressure_bar'])
        x = [r['pressure_bar'] for r in select]
        axes[0].loglog(x,[r['native_total_s1'] for r in select],color=color,label=label)
        good=[r for r in select if r['projected_valid']]
        axes[0].loglog([r['pressure_bar'] for r in good],[r['projected_total_s1'] for r in good],
                       'o',mfc='white',ms=4,color=color)
        axes[1].semilogx([r['pressure_bar'] for r in good],
            [100*r['projected_total_relative_difference'] for r in good],'o-',ms=4,color=color)
    axes[0].set(xlabel='Ar pressure / bar',ylabel='Rate coefficient / s$^{-1}$',title='(a) ME2D (lines) and reduced solution (circles)')
    axes[0].set_ylim(10,1e8)
    axes[0].legend(frameon=False,fontsize=8)
    axes[1].set(xlabel='Ar pressure / bar',ylabel='Relative difference / %',title='(b) Reduced solution versus full ME2D')
    axes[1].axhline(0,color='.7',lw=.6)
    fig.savefig(folder/'external_2D_comparison.pdf')
    fig.savefig(folder/'external_2D_comparison.png',dpi=200)
    lines = ['External E,J master-equation verification','========================================', '',
        'All numerical work ran on the verified Mac Studio. The public ME2D',
        'scientific sources were compiled without modifications; an external',
        'adapter reads their normalized probability matrix before symmetrization.', '',
        'Reference and scope','-------------------','',
        'ME2D: https://github.com/amatsugi/me2d',
        'Revision: '+report['identity']['revision'],
        'Matsugi, JPCA 124 (2020) 6645-6659, DOI 10.1021/acs.jpca.0c05906.',
        'Matsugi, JPCA 125 (2021) 2532-2545, DOI 10.1021/acs.jpca.1c00666.', '',
        'The public CHF3 and n-propyl examples provide unchanged molecular',
        'parameters, thresholds and microcanonical RRKM inputs to both solvers.',
        'This verifies collision assembly and solution of the E,J equation.',
        'It does not independently validate the shared molecular statistical inputs.',
        'The correlated E,J collision formula is independently evaluated and',
        'normalized, then passed through the existing thermal-pair assembler.',
        'The separable default energy/angular bath is not substituted for it.', '',
        'Finite test plan','----------------','',
        'Energy grains 500/250 cm-1, J spacings 40/20; grids (500,40),',
        '(250,40), (250,20). E ceiling 50000 cm-1, J ceilings 250 (CHF3)',
        'and 200 (n-propyl). Ar pressures 0.1, 1, 10, 100 bar;',
        'T = 1500/2000 K (CHF3), 1000 K (n-propyl): 36 cases.',
        'All collision tails on each finite domain are retained. These grids',
        'are coarser than the upstream printed examples: the reported rates',
        'are numerical comparison cases, not grid-converged molecular predictions.', '',
        'Results','-------','']
    lines += [f'{k}: {v}' for k,v in summary.items()]
    lines += ['', 'Stationary solutions compare the existing sparse solver to native',
        'LinEq/Cholesky with the same normalized thermal source. Rates are flux',
        'divided by total residence population, with channel branching retained.',
        'The resident first-order low-frequency reduction is compared separately',
        'with native full inverse iteration (Cholesky, rtol=1e-10). Its residual',
        'qualification threshold remains 1%; the internal Krylov target is 1e-9.', '',
        'Qualification limit and timings','-------------------------------','',
        'The ordinary CSE iteration qualifies in three of twelve coarse cases.',
        'Eight exhaust their iteration budget; one fails mode qualification.',
        'The successful stationary and projected calculations are separate paths.',
        'No speed advantage over ME2D is established. Dense correlated-kernel',
        'storage and generic sparse assembly/solution cost more here than the',
        'specialized native C++ implementation. Raw component times are retained;',
        'single runs are not statistical performance benchmarks.', '',
        'The check covers one-well/one- and two-product E,J models. External',
        'multiwell E,J qualification remains outside these results.']
    (folder/'README.rst').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
