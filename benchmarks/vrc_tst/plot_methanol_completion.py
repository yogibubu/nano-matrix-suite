"""Publication figure from frozen molecular capture/network results."""
import argparse,json
from pathlib import Path
from qualify_rigid_water import verify_host


def run(root,output):
    verify_host()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    source=json.loads((root/'signed_inverse_power_flux/source.json').read_text())
    fit=json.loads((root/'signed_inverse_power_flux/fit.json').read_text())
    resolved=np.load(root/'resolved_capture_final/resolved_flux.npz')
    network=json.loads((root/'network_final_de20/result.json').read_text())
    plt.rcParams.update({'font.size':11.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(11.4,3.4),layout='constrained')
    radii=[4.,4.5,5.,5.5,6.,7.,8.]
    colors=['#245c78','#b16b39','#608657']
    for i,(t,col)in enumerate(zip([200,300,500],colors)):
        reference=np.array([x['rates_cm3_molecule_s'][i]for x in source])
        prediction=np.array([x['rates_cm3_molecule_s'][i]for x in fit])
        axes[0].plot(radii,(prediction/reference-1)*100,marker=['o','s','^'][i],linestyle=['-','--',':'][i],color=col,label=f'{t} K',ms=4)
    axes[0].axhline(0,color='.6',lw=.7);axes[0].set(xlabel='Contact distance / Å',ylabel='Fitted / source flux − 1 / %',title='(a) Fitted entrance flux')
    axes[0].legend(frameon=False)
    e=resolved['energy_cm'];j=resolved['j'];values=resolved['crp']
    selected=(e<=5000);js=j<=180
    image=axes[1].pcolormesh(e[selected],j[js],np.ma.masked_less_equal(values[js][:,selected],0),
        norm=LogNorm(vmin=1e-1,vmax=np.max(values[js][:,selected])),shading='auto',cmap='cividis')
    fig.colorbar(image,ax=axes[1],label='N(E,J)',shrink=.8)
    axes[1].set(xlabel='Energy / cm⁻¹',ylabel='Total mechanical J',title='(b) Resolved capture')
    rows=[x for x in network['rows']if x['pressure_Pa']==1e5];t=np.array([x['temperature_K']for x in rows])
    for label,col,marker in [('H2O+CH2OH',colors[0],'o'),('H2O+CH3O',colors[1],'s')]:
        axes[2].semilogy(t,[x['rates_cm3_molecule_s'][label]for x in rows],marker+'-',color=col,
            label='CH₂OH + H₂O'if'CH2OH'in label else'CH₃O + H₂O',ms=4)
    axes[2].set(xlabel='Temperature / K',ylabel='k / cm³ molecule⁻¹ s⁻¹',title='(c) Product channels, 1 bar')
    axes[2].legend(frameon=False)
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/'methanol_complete_workflow.pdf');fig.savefig(output/'methanol_complete_workflow.png',dpi=180)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.root,a.output)
