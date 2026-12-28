"""Summarize a verified sparse cascade and render its coverage and photon yields."""
import argparse
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True,help='Fixed cascade report directory')
args=parser.parse_args()
p=args.output
v=json.loads((p/'acquisition/verification.json').read_text())
assert v['target_reached'] and max(v['unresolved_probability'])<.01
stages=sorted((p/'verified_stages').glob('[0-9]*'));history=[]
for stage in stages:
 r=json.loads((stage/'report.json').read_text())
 for row in r['history']:
  if history and row['sources']==history[-1]['sources']:
   np.testing.assert_allclose(row['unresolved_probability'],history[-1]['unresolved_probability'],rtol=1e-12,atol=1e-12)
   continue
  history.append(row)
q=np.asarray([r['unresolved_probability'] for r in history]);assert np.max(np.diff(q,axis=0))<1e-11
with np.load(p/'acquisition/cascade.npz') as c:
 e=c['energies_cm'];f=c['frontier'];edges=c['frequency_edges_cm'];hist=c['photon_yields'];bins=(edges[1:]+edges[:-1])/2
with np.load(p/'acquisition/spectrum.npz') as c:grid=c['grid_cm'];profile=c['CH_profile']
sigma=10/np.sqrt(8*np.log(2));bounds=[]
for m,name in enumerate(('M+E','M')):
 raw=float(hist[m,(bins>=2800)&(bins<3400)].sum());broad=float(np.trapezoid(profile[m],grid))
 u=float(f[m]@np.floor(e/2800));ug=float(f[m]@np.floor(e/(2800-8*sigma)))
 bounds.append(dict(model=name,remaining_CH_photons_upper_bound=u,remaining_broadened_CH_photons_upper_bound=ug,
                   resolved_CH_photons=raw,resolved_broadened_CH_photons=broad,
                   relative_missing_CH_yield_upper_bound=u/raw,relative_missing_broadened_CH_yield_upper_bound=ug/broad))
seconds=sum(json.loads((s/'report.json').read_text())['seconds'] for s in stages)
summary=dict(verified=True,states=len(e),complete_sources=v['verified_sources'],downward_entries=v['verified_downward_entries'],
             canonical_bare_pairs=v['canonical_bare_pairs'],nonzero_order_pairs=v['nonzero_order_pairs'],
             unresolved_probability=v['unresolved_probability'],summary=v['summary'],CH_bounds=bounds,
             acquisition_stage_seconds=seconds,stages=len(stages),history=history,visited_states=v['visited_states'],
             positive_frontier_states=v['positive_frontier_states'],positive_terminal_states=v['positive_terminal_states'],
             initial_states=v['initially_populated_states'],new_electronic_jobs=0,
             scope='Strict one-percent first-hit coverage on the fixed unfitted 9811-state model; known dark terminal energy is separate. No force-field or state-cutoff convergence claim.')
(p/'converged_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
fig,axes=plt.subplots(1,3,figsize=(12,3.4))
for m,name in enumerate(('M+E','M')):
 axes[0].plot([r['sources'] for r in history],100*q[:,m],label=name)
 axes[1].step(bins,hist[m],where='mid',label=name)
 axes[2].plot(grid,profile[m],label=name)
axes[0].axhline(1,color='0.5',ls=':',lw=1);axes[0].set_yscale('log')
axes[0].set_xlabel('Complete source columns');axes[0].set_ylabel('Unresolved first-hit probability (%)')
axes[1].set_xlabel(r'Photon wavenumber (cm$^{-1}$)');axes[1].set_ylabel(r'Photons per preparation / 10 cm$^{-1}$ bin')
axes[2].set_xlabel(r'Photon wavenumber (cm$^{-1}$)');axes[2].set_ylabel(r'Photons per preparation / cm$^{-1}$')
axes[1].set_xlim(0,3500);axes[2].set_xlim(2800,3400)
for ax in axes:ax.legend(frameon=False)
fig.tight_layout();fig.savefig(p/'naphthalene_cascade.pdf');fig.savefig(p/'naphthalene_cascade.png',dpi=190);plt.close(fig)
print(json.dumps({k:v for k,v in summary.items() if k!='history'},indent=2))
