"""Render the frozen, qualified PES saddle geometries; no optimization."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

repo=Path(__file__).resolve().parents[2]
report=repo/'docs/reports/oh_ch3oh_qualification_20261030'
out=repo/'docs/papers/figures/sct_sctst'
final='--final' in sys.argv
xyzout=report/('final_structures' if final else 'structures');xyzout.mkdir(exist_ok=True)
fig=plt.figure(figsize=(10,4.0),facecolor='white')
for panel,(name,donor,H) in enumerate([('R1_TS_1',0,2),('R2_TS_1',1,5)]):
    if final and panel==0:
        d=json.loads((report/'electronic_reference/revDSD_jun_cc_pVTZ'/name/'LINK_stationary_result.json').read_text())
        x=np.array(d['final_geometry']);level='revDSD-PBEP86-D3(BJ)/jun-cc-pVTZ'
    else:
        d=json.loads((report/'output'/(name+'.json')).read_text());x=np.array(d['xyz_A']);level='PES-2022'
    atoms=['C','O','H','H','H','H','O','H']
    (xyzout/(name+'.xyz')).write_text('8\n'+level+'; acquired saddle; coordinates in angstrom\n'+'\n'.join(a+' '+' '.join(f'{v:.12f}' for v in row) for a,row in zip(atoms,x))+'\n')
    ex=x[6]-x[donor];ex/=np.linalg.norm(ex)
    ey=x[1-donor]-x[donor];ey-=ex*(ey@ex);ey/=np.linalg.norm(ey);ez=np.cross(ex,ey)
    y=(x-x.mean(axis=0))@np.column_stack((ex,ey,ez))
    ax=fig.add_subplot(1,2,panel+1,projection='3d');ax.set_proj_type('ortho')
    bonds=[(0,1),(0,2),(0,3),(0,4),(1,5),(6,7)]
    for a,b in bonds:
        if {a,b}=={donor,H}:continue
        ax.plot(*y[[a,b]].T,color='#7c8990',lw=3,solid_capstyle='round',zorder=1)
    for a,b in [(donor,H),(H,6)]:
        ax.plot(*y[[a,b]].T,color='#b78723',lw=2,ls=(0,(3,2)))
    colors=[('#e1ab2f' if i==H else {'C':'#495966','O':'#d15a4d','H':'#eef0f2'}[a]) for i,a in enumerate(atoms)]
    sizes=[180 if a=='C' else 210 if a=='O' else 100 for a in atoms]
    ax.scatter(*y.T,s=sizes,c=colors,edgecolors='#64727c',linewidths=.6,depthshade=False)
    ax.set_box_aspect((1.45,1,1))
    from mpl_toolkits.mplot3d import proj3d
    best=(-1,None)
    for elev in [15,25,35]:
        for azim in [-110,-100,-90,-80,-70]:
            ax.view_init(elev=elev,azim=azim)
            px,py,_=proj3d.proj_transform(*y.T,ax.get_proj());pts=np.column_stack((px,py))
            distances=np.linalg.norm(pts[:,None,:]-pts[None,:,:],axis=2);distances+=np.eye(len(y))*100
            score=distances.min()/max(np.ptp(px),np.ptp(py))
            if score>best[0]:best=(score,(elev,azim))
    ax.view_init(elev=best[1][0],azim=best[1][1]);ax.set_axis_off()
    center=(y.min(axis=0)+y.max(axis=0))/2;span=max(np.ptp(y,axis=0))*1.05
    ax.set_xlim(center[0]-span*.5,center[0]+span*.5);ax.set_ylim(center[1]-span*.38,center[1]+span*.38);ax.set_zlim(center[2]-span*.38,center[2]+span*.38)
    label='C–H abstraction' if panel==0 else 'O–H abstraction'
    ax.set_title(f'({chr(97+panel)})  {label}',fontsize=13,color=['#216b87','#a94c38'][panel],pad=-4)
    a=np.linalg.norm(x[donor]-x[H]);b=np.linalg.norm(x[6]-x[H])
    ax.text2D(.5,-.01,f'Breaking: {a:.3f} Å     Forming: {b:.3f} Å',transform=ax.transAxes,ha='center',fontsize=11)
    u=x[donor]-x[H];v=x[6]-x[H]
    angle=np.degrees(np.arctan2(np.linalg.norm(np.cross(u,v)),u@v))
    angular_label='C–H–O' if panel==0 else 'O–H–O'
    ax.text2D(.5,-.105,f'{angular_label}: {angle:.2f}°',transform=ax.transAxes,ha='center',fontsize=11)

fig.subplots_adjust(left=.02,right=.98,bottom=.12,top=.94,wspace=.03)
stem='methanol_TS_structures_final' if final else 'methanol_TS_structures'
for ext in ['pdf','png','jpg']:fig.savefig(out/(stem+'.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
print('Rendered both frozen saddle structures and XYZ files')
