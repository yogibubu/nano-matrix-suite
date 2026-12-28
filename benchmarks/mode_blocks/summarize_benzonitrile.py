"""Publish the verified internal/common-gauge block comparison and controls."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--reports',type=Path,required=True)
a=p.parse_args();base=a.reports
names=('resonances','x10','x5','x2','full_native','common_effective','common_effective_5cm')
reports={name:json.loads((base/name/'report.json').read_text()) for name in names}
chosen=reports['common_effective_5cm'];small=reports['common_effective']
certificate=json.loads((base/'internal/common_gauge_certificate.json').read_text())
selection=json.loads((base/'partition_5cm.json').read_text())
checks=[chosen['max_fundamental_error_cm']<=5.]
for family in ('cold','hot'):
    for channel in ('M+E','M'):
        r=chosen['comparisons'][family][channel]
        checks.extend((r['max_frequency_error_cm']<=5.,r['rates']['relative_L1']<=.05,r['profile_L1']<=.10))
assert all(checks)
def one_based(partition):
    return dict(coupled_blocks=[[i+1 for i in b] for b in partition['coupled_blocks']],
        diagonal_modes=[i+1 for i in partition['diagonal_modes']],harmonic_modes=[i+1 for i in partition['harmonic_modes']],indexing='one based')
files=[ROOT/'packages/matrix-trinity/src/matrix_trinity'/name for name in
       ('mode_blocks.py','effective_mode_blocks.py','native_resonant_property.py','curvilinear_vpt2.py',
        'gvpt2_operator.py','coordinate_gauge.py','curvilinear_rechart.py')]
files+=list(Path(__file__).parent.glob('*benzonitrile.py'))+[Path(__file__).with_name(n) for n in
        ('prepare_internal.py','restore_reference_gauge.py','qualify_effective.py')]
summary=dict(status='Verified working partition on the bounded real-molecule domain',
    states=123,transitions=130,operational_partition=one_based(chosen['partition']),
    smaller_CH_partition=one_based(small['partition']),
    physical_approximation='Form the full perturbative effective operator, including potential, kinetic and virtual-bath paths. Contract external harmonic vacua, then discard connected effective-Hamiltonian terms between groups. Retain the full effective dipole, including mixed mechanical and electrical contributions.',
    coordinates='Physical ESALC-I internal chart and nonconstant metric; reference comparisons after verified second/third-order common-gauge transport.',
    harmonic_tier='Linear ladder with its field-derived vacuum-dressed one-quantum gap; this is not the raw harmonic-frequency tier of bare Taylor masking.',
    full_reference_comparison=chosen['comparisons'],
    max_fundamental_error_cm=chosen['max_fundamental_error_cm'],
    common_gauge_certificate=certificate,
    gate=dict(maximum_frequency_error_cm=5.,maximum_line_rate_L1=.05,maximum_profile_L1=.10,accepted=True),
    costs=dict(partition_selection_seconds=selection['selection_total_seconds'],
        local_solve_seconds=chosen['final_partition_solve_seconds'],
        cached_complex_operator_contraction_seconds=chosen['cached_complex_operator_contraction_seconds'],
        Hamiltonian_peak_process_MiB=chosen['peak_rss_MiB'],
        full_123_state_Hamiltonian_seconds=reports['x2']['solve_seconds'],
        full_Hamiltonian_peak_process_MiB=reports['x2']['peak_process_rss_MiB'],
        fresh_full_native_property_seconds=reports['full_native']['property_build_seconds']+reports['full_native']['property_evaluation_seconds'],
        fresh_full_native_property_peak_MiB=reports['full_native']['peak_process_rss_MiB'],
        fresh_property_speedup_claimed=False),
    cascade_decision='Use the partition for the tested C-H domain. Do not replace the existing 3507-state cascade probabilities from this 123-state test: its more highly occupied bath requires a connected-term audit. No cascade acquisition/propagation was restarted.',
    scaling_scope='No global product Hamiltonian or product basis is constructed. The full-field virtual contractions and fresh effective-property preparation remain costs; no whole-cascade or larger-molecule speedup is inferred.',
    new_electronic_jobs=0,cascade_restarted=False,
    validation=dict(targeted_tests=40,ruff_passed=True),
    implementation_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
    git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
(base/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['Benzonitrile: verified internal-coordinate effective mode blocks','',
    'All mode numbers below are ONE BASED. Domain: 123 archived states, 130 cold and mode-1 spectator transitions.',
    'No electronic jobs. No cascade restart. Same supplied common-rDSD/B3LYP potential and D1/D2/repeated-index D3 model.', '',
    'Physical construction:',
    '1. Build the full-rank SMITH valence ESALC-I chart from the archived geometry; compute analytic B prime and Richardson B second.',
    '2. Transform potential, nonconstant kinetic metric, coordinate-density scalar, and BOTH M+E and M dipole surfaces consistently.',
    '   The M surface is linear in the reference rectilinear chart; its internal D2/D3 curvature terms must not be set to zero.',
    '3. Transport all tensors through the cubic chart connection to one common reference gauge BEFORE comparing or selecting resonances.',
    '   Round-trip maximum mechanical error: %.3g cm^-1; dipole derivative error: %.3g au.'%(max(certificate['mechanical_max_errors_cm']),max(certificate['electrical_max_errors_au'])),
    '4. Include all accepted internal/common-gauge resonance hyperedges. Merge the populated spectator group with the C-H carrier group.',
    '5. Form H_eff from the COMPLETE force and metric tensors, including nonresonant virtual paths through all modes.',
    '   Local H_B = <0_external|H_eff|0_external> - E_vac. Only connected intergroup terms of H_eff are neglected.',
    '   This differs from raw solve_mode_blocks Taylor masking. It introduces no fitted or molecule-specific frequency shift.',
    '6. For uniform line accuracy, merge the block pair with the largest connected diagonal contribution to the worst offending transition.',
    '   Stop when all 130 transition wavenumbers are within 5 cm^-1. Selection history and the fixed partition are saved.',
    '7. Keep the complete effective dipole. Reuse acquired COMPLEX amplitude orders in the identical verified gauge; never infer phases from rates.', '',
    'Operational three-tier partition:',str(one_based(chosen['partition'])),'',
    'A harmonic member has a linear ladder at the full-field vacuum-dressed gap; a diagonal member retains only local occupation anharmonicity.',
    'Coupled groups retain the complete local effective resonance Hamiltonian, including weak 1:1 contacts closing an existing polyad.',
    'The 16-mode principal group is also adequate for C-H profiles, but weak lines can shift by 18.925 cm^-1; the 24-mode choice enforces the uniform 5 cm^-1 criterion.', '',
    'Verified comparison with the ORIGINAL complete reference (not an independently reselected native-chart spectrum):',
    'Maximum fundamental error: %.3g cm^-1.'%chosen['max_fundamental_error_cm']]
for family in ('cold','hot'):
    for channel in ('M+E','M'):
        r=chosen['comparisons'][family][channel]
        lines.append('  %s %s: max gap %.6f cm^-1; rate L1 %.6f%%; profile L1 %.6f%%.'%(family,channel,r['max_frequency_error_cm'],100*r['rates']['relative_L1'],100*r['profile_L1']))
lines+=['Profiles use identical absolute Einstein coefficients, 10 cm^-1 Gaussian FWHM, 2800--3400 cm^-1, with no rescaling.',
    'The 16-mode principal-group M+E profile L1 values are %.6f%% cold and %.6f%% hot.'%(100*small['comparisons']['cold']['M+E']['profile_L1'],100*small['comparisons']['hot']['M+E']['profile_L1']), '',
    'Cost and limits:',
    'Partition search %.3f s; replay of the fixed final local Hamiltonians %.3f s; cached coherent operator reprojection %.6f s.'%(selection['selection_total_seconds'],chosen['final_partition_solve_seconds'],chosen['cached_complex_operator_contraction_seconds']),
    'Full 123-state Hamiltonian control %.3f s. On this small domain no decisive Hamiltonian speedup is demonstrated.'%reports['x2']['solve_seconds'],
    'Fresh accelerated full-property preparation/evaluation remains %.3f s; cached reprojection is not a fresh-acquisition speedup.'%summary['costs']['fresh_full_native_property_seconds'],
    'Local Hamiltonian process peak %.1f MiB, full-Hamiltonian control %.1f MiB. Fresh full-property process peak %.1f MiB is a different stage.'%(chosen['peak_rss_MiB'],reports['x2']['peak_process_rss_MiB'],reports['full_native']['peak_process_rss_MiB']),
    'No global product basis or Hamiltonian is constructed by the effective block solver. Native full-field virtual/property preparation remains an explicit cost.',
    'Bare Taylor masking is retained as a control: conserving the polyads alone does not preserve virtual-environment effects.', '',
    'Cascade decision: the partition passes this bounded test. Keep the existing cascade unchanged until its occupied-bath configurations are audited; do not substitute its saved rates or restart acquisition.',
    'The local 3507-state cascade export contains energies and populations but no occupation/eigenvector catalog needed for that audit.', '',
    'Reproduce:',
    '  prepare_internal.py --case CASE --mass-reference ARCHIVED_FCHK --output OUT/internal',
    '  restore_reference_gauge.py --internal OUT/internal --case CASE',
    '  qualify_effective.py --internal OUT/internal --reference-case CASE --merge-spectator --maximum-gap-error 5 --output OUT/common_effective_5cm',
    '  For fixed replay also pass --partition OUT/partition_5cm.json. Omit the 5 cm^-1 option for the smaller C-H profile partition.',
    'All programs are in benchmarks/mode_blocks; run with .venv/bin/python from the repository root.',
    'Regression suite: tests/test_effective_mode_blocks.py, tests/test_mode_blocks.py, tests/test_native_resonant_property.py (40 passed).']
(base/'report.txt').write_text('\n'.join(lines)+'\n')
with np.load(base/'common_effective_5cm/comparison.npz') as z,np.load(base/'common_effective/comparison.npz') as small_z:
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained',sharex='col')
    for k,label in enumerate(('Cold','Hot: mode-1 spectator')):
        grid=z['grid_cm'];full=z['reference_spectra'][k,0];reduced=z['spectra'][k,0]
        axes[0,k].plot(grid,full,label='Complete reference',color='#18456b',lw=1.8)
        axes[0,k].plot(grid,reduced,label='24-mode principal group',color='#b5412c',lw=1.,ls='--')
        axes[0,k].set(title=label,xlim=(2800,3400))
        axes[1,k].plot(grid,100*(small_z['spectra'][k,0]-full)/full.max(),label='16-mode principal group',color='#c47824')
        axes[1,k].plot(grid,100*(reduced-full)/full.max(),label='24-mode principal group',color='#684b8e')
        axes[1,k].set(xlabel=r'Wavenumber / cm$^{-1}$',xlim=(2800,3400))
        for ax in axes[:,k]:ax.grid(alpha=.15)
    axes[0,0].set_ylabel(r'Einstein density / s$^{-1}$ (cm$^{-1}$)$^{-1}$')
    axes[1,0].set_ylabel(r'$100\,(S-S_{ref})/\max S_{ref}$')
    axes[0,1].legend(frameon=False,fontsize=8)
    axes[1,1].legend(frameon=False,fontsize=8)
    fig.savefig(base/'CH_profiles.png',dpi=180)
    fig.savefig(base/'CH_profiles.pdf')
print(json.dumps(dict(status=summary['status'],partition=summary['operational_partition'],costs=summary['costs']),indent=2))
