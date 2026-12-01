#!/usr/bin/env python3
"""Show separate n/sigma/pi endpoints with training molecules identified."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();data=json.loads(args.input.read_text())
fig,axes=plt.subplots(1,3,figsize=(10.5,3.4),sharey=True,layout='constrained')
for ax,family,title,color in zip(axes,('npi','ppi','spi'),(r'$n\rightarrow\pi^*$',r'$\pi\rightarrow\pi^*$',r'$\sigma\rightarrow\pi^*$'),('#377eb8','#4daf4a','#e41a1c')):
 rows=[r for r in data['rows'] if r['family']==family]
 for r in rows:
  ax.scatter(r['reference_ev'],r['two_channel_corrected_ev']-r['reference_ev'],s=25,marker='x',color='.65',linewidths=1.)
  marker='s' if r['sigma_training_molecule'] else 'o'
  ax.scatter(r['reference_ev'],r['error_ev'],s=45,marker=marker,facecolors=color if r['automatic_eligible'] else 'none',edgecolors=color,linewidths=1.3)
 ax.axhline(0.,color='.25',lw=.9);ax.grid(alpha=.2)
 ax.set_title(f'{title}\n{len(rows)} targets',fontsize=11)
 ax.set_xlabel('QUEST reference energy (eV)');ax.set_ylim(-4.1,3.55)
axes[0].set_ylabel('Corrected energy - QUEST (eV)')
axes[2].annotate('HSiF: independent',xy=(3.059,3.018568),xytext=(4.4,2.65),arrowprops=dict(arrowstyle='-',color='.3'),fontsize=8)
axes[2].annotate('Diazirine',xy=(7.271,-2.668091),xytext=(5.2,-2.5),arrowprops=dict(arrowstyle='-',color='.3'),fontsize=8)
fig.suptitle('Three posthoc endpoints (colours); previous two endpoints (grey crosses)\nSquares: sigma-training molecule; circles: independent; open: acceptor unresolved',fontsize=10)
args.output.parent.mkdir(parents=True,exist_ok=True)
for extension in ('pdf','png'):fig.savefig(args.output.with_suffix('.'+extension),dpi=220)
plt.close(fig)
