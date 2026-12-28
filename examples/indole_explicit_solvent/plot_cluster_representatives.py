"""Publication-format views of the sampled KEYMAKER indole representatives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from matrix_chem.topology.covalent_radii import covalent_radius
from matrix_chem.topology.elements import atomic_number
from matrix_cypher.solvent import solute_solvent_hydrogen_bond_membership


def read_xyz(path):
    lines=Path(path).read_text().splitlines();rows=[r.split() for r in lines[2:]]
    assert len(rows)==int(lines[0])
    return [r[0] for r in rows],np.array([[float(v) for v in r[1:4]] for r in rows])


def main():
    p=argparse.ArgumentParser();p.add_argument('clusters',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    root=a.clusters.resolve();data=json.loads((root/'representatives.json').read_text());groups=data['groups']
    assert 5<=len(groups)<=7 and data['frame_count']==4000
    geometries=[read_xyz(root/'representatives'/r['id']/'qm_region.xyz') for r in groups]
    radii=np.array([covalent_radius(atomic_number(e)) for e in geometries[0][0][:16]])
    solute=geometries[0][1][:16];pairs=[]
    for i in range(16):
        for j in range(i):
            if np.linalg.norm(solute[i]-solute[j])<1.25*(radii[i]+radii[j]):pairs.append((i,j))
    ext=np.max(np.abs(np.vstack([x for _,x in geometries])),axis=0)+.5
    colors={'C':'#40464f','N':'#285db7','O':'#d8493e','H':'#f1f3f5'}
    sizes={'C':48,'N':65,'O':53,'H':16}
    rows=int(np.ceil(len(groups)/3));perrow=[len(groups)//rows+(i<len(groups)%rows) for i in range(rows)]
    fig=plt.figure(figsize=(15,4.7*rows),facecolor='white');grid=fig.add_gridspec(rows,6,left=.01,right=.99,bottom=.12,top=.86,wspace=.02,hspace=.18)
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
    for k,(record,(elements,x)) in enumerate(zip(groups,geometries,strict=True)):
        row=next(i for i in range(rows) if k<sum(perrow[:i+1]));col=k-sum(perrow[:row]);start=(6-2*perrow[row])//2+2*col
        ax=fig.add_subplot(grid[row,start:start+2],projection='3d');ax.set_proj_type('ortho');ax.view_init(elev=27,azim=-65)
        for i,j in pairs:
            ax.plot(*x[[i,j]].T,color='#64707c',lw=1.35,alpha=.95,zorder=1)
        water=x[16:].reshape(-1,3,3)
        for w in water:
            for h in [1,2]:ax.plot(*w[[0,h]].T,color='#c98681',lw=.95,zorder=1)
        membership=solute_solvent_hydrogen_bond_membership(x[:16],water[None],solute_acceptor_sites=(),solute_donor_pairs=((0,9),))
        for idx in np.flatnonzero(membership.molecule_membership[0]):
            ax.plot(*np.vstack([x[9],water[idx,0]]).T,color='#25836e',lw=1.45,ls='--',zorder=2)
        for e in ['C','N','O','H']:
            mask=np.array(elements)==e
            ax.scatter(*x[mask].T,s=sizes[e],c=colors[e],edgecolors='#a4abb2' if e=='H' else colors[e],linewidths=.45,depthshade=False,zorder=4)
        ax.set(xlim=(-ext[0],ext[0]),ylim=(-ext[1],ext[1]),zlim=(-ext[2],ext[2]));ax.set_box_aspect(ext.copy(),zoom=1.35);ax.set_axis_off()
        ax.set_title(f"{record['id']}  |  {100*record['probability']:g}%",fontsize=14,fontweight='bold',pad=2)
        ax.text2D(.5,.96,f"{record['qm_water_count']} waters  |  {record['NH_donated_hbonds']} N-H...O bonds",transform=ax.transAxes,ha='center',va='top',fontsize=10,color='#495666')
    fig.text(.5,.966,'Indole hydration: six representative environments' if len(groups)==6 else f"Indole hydration: {len(groups)} representative environments",ha='center',va='top',fontsize=20,fontweight='bold',color='#202b38')
    fig.text(.5,.924,'4,000 production configurations  |  cluster populations from molecular dynamics',ha='center',va='top',fontsize=12,color='#536173')
    handles=[Line2D([],[],marker='o',ls='',markerfacecolor=colors[e],markeredgecolor='#a4abb2' if e=='H' else colors[e],label=e,markersize=7) for e in ['C','N','O','H']]
    handles.append(Line2D([],[],color='#25836e',ls='--',label='N-H...O hydrogen bond'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.052),ncol=5,frameon=False,fontsize=10)
    fig.text(.5,.023,'Sampled structures nearest the descriptor-space centroids. Each quantum region contains the same 15 nearest whole waters.',ha='center',fontsize=10,color='#536173')
    a.output.parent.mkdir(exist_ok=True,parents=True)
    for suffix in ['.pdf','.svg','.png']:fig.savefig(a.output.with_suffix(suffix),dpi=260,facecolor='white')
    plt.close(fig)
    print(a.output.with_suffix('.pdf'))


if __name__=='__main__':main()
