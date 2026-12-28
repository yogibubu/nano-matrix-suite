#!/usr/bin/env python3
"""Plot saved matched molecular calculations; all numerical work stays on Oracle."""
import argparse
import json
from pathlib import Path
import socket
import resource
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':
        raise RuntimeError('Scientific processing requires Oracle')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with np.load(a.directory/'potential-cuts.npz',allow_pickle=False) as data:
        fig,axes=plt.subplots(2,3,figsize=(10.2,6.1),constrained_layout=True)
        for row,state in enumerate(('S0','T1')):
            modes={'S0':[20,22,23],'T1':[10,19,23]}[state]
            for col,index in enumerate((0,2,6)):
                ax=axes[row,col]
                ax.plot(data[state+'_radius'],data[state+'_harmonic'][index],':',color='.5',label='Harmonic')
                ax.plot(data[state+'_radius'],data[state+'_quartic'][index],color='#b45309',label='Rectilinear quartic')
                ax.plot(data[state+'_radius'],data[state+'_native'][index],color='#0369a1',label='ZAFF')
                ax.set_title(state+': '+('mode '+str(modes[index]) if index<3 else 'mixed direction'))
                ax.set_xlabel('Signed dimensionless displacement')
                if col==0: ax.set_ylabel(r'$V-V(0)$ / cm$^{-1}$')
                ax.grid(alpha=.18)
        axes[0,0].legend(fontsize=8)
        fig.savefig(a.directory/'potential-comparison.pdf')
        fig.savefig(a.directory/'potential-comparison.png',dpi=170)
        plt.close(fig)
    levels=json.loads((a.directory/'levels-comparison.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),constrained_layout=True)
    q=np.array(levels['S0_quartic_levels_cm']);z=np.array(levels['S0_native_levels_cm'])
    n=np.arange(len(q))
    axes[0].plot(n,q-q[0],'o-',label='Rectilinear quartic',color='#b45309')
    axes[0].plot(n,z-z[0],'s--',label='ZAFF',color='#0369a1')
    axes[0].set_xlabel('Energy-ordered level index')
    axes[0].set_ylabel(r'$E_n-E_0$ / cm$^{-1}$')
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.18)
    im=axes[1].imshow(levels['S0_squared_overlap_matrix'],origin='lower',vmin=0,vmax=1,cmap='Blues')
    axes[1].set_xlabel('ZAFF level index');axes[1].set_ylabel('Quartic level index')
    fig.colorbar(im,ax=axes[1],label='Squared overlap')
    fig.savefig(a.directory/'levels-comparison.pdf')
    fig.savefig(a.directory/'levels-comparison.png',dpi=170)


if __name__=='__main__':main()
