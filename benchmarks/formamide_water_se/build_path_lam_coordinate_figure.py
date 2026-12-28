"""Draw terminal-H angular tangents and a prescribed collective path tangent."""
import argparse,json,os,hashlib
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('chart','path','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Verified compute host required')
    from matrix_dvr.internal_tree import InternalTreeChart
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg=json.loads(a.chart.read_text());tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])));ref=tree.geometry(np.array(cfg['reference_values']));active=cfg['active_indices'];jet=tree.cartesian_jet(ref);D=jet['tangent'][:,active[:3]].reshape(len(ref),3,3)
    z=np.load(a.path);x=z['coordinates_A'][0];u,_,v=np.linalg.svd((x-x.mean(0)).T@(ref-ref.mean(0)));R=u@np.diag([1,1,np.linalg.det(u@v)])@v
    water=z['derivatives_A_per_rad'][0]@R
    fig=plt.figure(figsize=(11.2,3.1),layout='constrained');colors=['#56616d','#c94a4a','#3e73a7',*(['#e6e8ea']*4),'#c94a4a','#e6e8ea'];bonds=[(0,1),(0,2),(0,3),(2,4),(2,5),(7,6),(7,8)]
    names=[r'(a) $H_{\rm syn}$ out of plane',r'(b) $H_{\rm anti}$ out of plane',r'(c) $H_{\rm CO}$ out of plane','(d) Collective water exchange']
    atoms=[tree.primitives[k].atoms[-1] for k in active[:3]]
    for panel in range(4):
        ax=fig.add_subplot(1,4,panel+1,projection='3d');moved=[atoms[panel]] if panel<3 else [6,8]
        for i,j in bonds:ax.plot(*ref[[i,j]].T,color='#747e88',lw=1.8)
        ax.plot(*ref[[5,7]].T,color='#a6b3bd',ls=':',lw=1.3)
        for i,xyz in enumerate(ref):ax.scatter(*xyz,s=42 if i>2 and i!=7 else 110,c='#d99525' if i in moved else colors[i],edgecolor='#4a545e',linewidth=.4,depthshade=False)
        vectors=D[:,:,panel] if panel<3 else water
        for i in moved:
            d=vectors[i];d=.52*d/np.linalg.norm(d)
            for sign in (-1,1):ax.quiver(*ref[i],*(sign*d),color='#b86d07',linewidth=1.7,arrow_length_ratio=.28)
        ax.set_title(names[panel],fontsize=10,pad=2);ax.view_init(elev=15,azim=-55);ax.set_axis_off();ax.set_box_aspect((1.2,1,1.4));ax.set(xlim=(-2.8,2.8),ylim=(-1.7,1.7),zlim=(-1,4.5))
    a.output.mkdir(parents=True,exist_ok=True)
    for suffix in ('pdf','png'):fig.savefig(a.output/('Ic_four_LAM_coordinates.'+suffix),dpi=220)
    (a.output/'coordinates_provenance.json').write_text(json.dumps(dict(new_QM=0,arrow_scale='Directions only, independently normalized; not RMS amplitudes',chart_sha256=hashlib.sha256(a.chart.read_bytes()).hexdigest(),path_sha256=hashlib.sha256(a.path.read_bytes()).hexdigest()),indent=2)+'\n')


if __name__=='__main__':main()
