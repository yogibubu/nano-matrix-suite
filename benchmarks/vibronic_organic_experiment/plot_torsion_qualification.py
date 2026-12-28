"""Plot qualified torsional surfaces and their reserved E/G controls."""
from pathlib import Path
import argparse, importlib.util, json, socket, sys
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','reflection','fourier_module','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    spec=importlib.util.spec_from_file_location('architect_torsion_plot',a.fourier_module)
    ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref)
    source=json.loads(a.fit.read_text());phases=json.loads(a.reflection.read_text())
    if any(r.get('status')!='qualified' for r in source['states'].values()):raise ValueError('Both surfaces must qualify before plotting accepted fields')
    fig,axes=plt.subplots(2,2,figsize=(9.,7.2),constrained_layout=True)
    for col,(state,record) in enumerate(source['states'].items()):
        selected=next(c for c in record['candidates'] if c['name']==record['selected']);surface=ref.MultiMinimumFourierSurface.from_dict(selected['surface'])
        phase=np.asarray(phases['states'][state]['reflection_origin_radian']);grid=np.linspace(-np.pi/2,np.pi/2,121)
        V=np.asarray([[surface.derivatives(np.asarray([x,y])-phase)[0]*219474.6313705 for x in grid] for y in grid]);V-=V.min()
        image=axes[0,col].contourf(np.rad2deg(grid),np.rad2deg(grid),V,levels=18,cmap='viridis')
        fig.colorbar(image,ax=axes[0,col],label=r'$V-V_{\min}$ / cm$^{-1}$')
        axes[0,col].set(title=state.replace('S',r'$S_')+'$',xlabel=r'$\theta_1$ / degree',ylabel=r'$\theta_2$ / degree')
        for purpose,marker,color in [('fit','o','tab:blue'),('validation','x','tab:red')]:
            ids=[x for x in record['observations'] if x['purpose']==purpose];points=np.asarray([x['phases'] for x in ids]);angles=(points+phase+np.pi/2)%np.pi-np.pi/2
            axes[0,col].scatter(*np.rad2deg(angles).T,c='white' if purpose=='fit' else 'red',marker=marker,s=15,linewidths=.8)
            e=(np.asarray([x['energy'] for x in ids])-record['observations'][0]['energy'])*219474.6313705
            prediction=np.asarray([surface.derivatives(x['phases'])[0]*219474.6313705 for x in ids])
            axes[1,col].scatter(e,prediction-e,c=color,marker=marker,label=purpose,s=24)
        axes[1,col].axhline(50.,color='gray',ls='--',lw=.7);axes[1,col].axhline(-50.,color='gray',ls='--',lw=.7)
        axes[1,col].set(xlabel=r'QM energy from reference / cm$^{-1}$',ylabel=r'Fit minus QM / cm$^{-1}$')
        axes[1,col].legend(frameon=False)
    fig.savefig(a.output);plt.close(fig)


if __name__=='__main__':main()
