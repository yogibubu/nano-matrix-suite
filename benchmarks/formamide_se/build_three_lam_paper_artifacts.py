"""Build manuscript tables and scientific figures from completed FAM data.

Numerical processing is remote only. No electronic or DVR jobs are launched.
"""
from pathlib import Path
import hashlib,json,os,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from scipy.ndimage import gaussian_filter
from fit_three_hydrogen_surface import ROOT,BASE
from refine_three_hydrogen_surface import energy
from matrix_dvr.analytic_bath import AnalyticHarmonicBath
from matrix_dvr.coordinate_domains import TriangularGaussianDomain

OUT=ROOT/'paper_three_lam_artifacts'
LABELS=('parent','13C','15N','D_syn','D_anti')
NAMES=('Parent',r'$^{13}$C',r'$^{15}$N',r'D$_5$',r'D$_6$')
LATEX_NAMES=('Parent',r'$^{13}$C$_1$',r'$^{15}$N$_3$',r'D$_5$ (syn)',r'D$_6$ (anti)')
COLORS=('#243E59','#287F8E','#74A69B','#D39237','#B75151')


def save(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2)+'\n')


def table(name,caption,label,columns,heading,rows,note=''):
    text=r'\begin{table}[htbp]\centering\small'+'\n'
    text+=r'\caption{'+caption+r'}\label{'+label+'}\n'
    text+=r'\begin{tabular}{'+columns+r'}\toprule'+'\n'+heading+r'\\\midrule'+'\n'
    text+='\n'.join(' & '.join(row)+r' \\' for row in rows)+'\n'
    text+=r'\bottomrule\end{tabular}'+'\n'
    if note:text+=r'\par\smallskip\parbox{.97\linewidth}{\footnotesize '+note+'}\n'
    text+=r'\end{table}'+'\n';(OUT/'tables'/name).write_text(text)


def finish(fig,name):
    fig.savefig(OUT/'figures'/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(OUT/'figures'/f'{name}.png',dpi=200,bbox_inches='tight')
    plt.close(fig)


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote numerical processing only')
    for folder in ('figures','tables','data'):(OUT/folder).mkdir(parents=True,exist_ok=True)
    selected_path=ROOT/'full_geometry_refinement_fits/DVR3D_VAD_planar_relaxed_w1000/report/selected_result.json'
    selected=json.loads(selected_path.read_text());fit=selected['result']
    assembly=json.loads((BASE/'adiabatic_3D/isotopes/hybrid_assembly.json').read_text())
    model=json.loads((BASE/'analytic_fit_lowenergy/selected_potential.json').read_text())
    bath=AnalyticHarmonicBath.from_dict(json.loads((BASE/'adiabatic_3D/bath_model.json').read_text())['model'])
    source=np.load(BASE/'native_modal_source_3D.npz')
    parent_folder=BASE/'adiabatic_3D/isotopes/parent/Sbig_k4'
    parent=np.load(parent_folder/'ground_probability.npz');q,prob=parent['q'],parent['probability']
    provenance=json.loads((parent_folder/'provenance.json').read_text());domain=TriangularGaussianDomain.from_dict(provenance['domain'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,
        'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'savefig.facecolor':'white'})
    pairs=((0,1),(0,2),(1,2));numbers=(1,3,4);extent=(2.5,4.1,4.1)
    fig,axes=plt.subplots(2,3,figsize=(7.1,5.65),layout='constrained')
    plot_data={};densities=[];grids=[];energies=[]
    for k,(i,j) in enumerate(pairs):
        x=np.linspace(-extent[i],extent[i],141);y=np.linspace(-extent[j],extent[j],141)
        xx,yy=np.meshgrid(x,y,indexing='xy');points=np.zeros((xx.size,3));points[:,i]=xx.ravel();points[:,j]=yy.ravel()
        t=np.zeros_like(points)
        for axis in reversed(range(3)):
            scale=domain.axis_intercepts[axis]*np.exp(-np.sum(domain.taper_matrix[axis]*t*t,axis=1))
            t[:,axis]=(points[:,axis]-t@domain.shear_matrix[axis])/scale
        inside=np.all(abs(t)<=1+1e-12,axis=1)
        v=np.full(len(points),np.nan);v[inside]=energy(model,points[inside])+bath.evaluate(points[inside])['energy_lowering']
        energies.append(v.reshape(xx.shape));grids.append((xx,yy))
        density,xe,ye=np.histogram2d(q[:,i],q[:,j],bins=70,range=[[-extent[i],extent[i]],[-extent[j],extent[j]]],weights=prob)
        density/=np.diff(xe)[:,None]*np.diff(ye)[None,:]
        plot_data[f'density_raw_{i}_{j}']=density.copy()
        density=gaussian_filter(density,1.5,mode='constant')
        density/=np.sum(density*np.diff(xe)[:,None]*np.diff(ye)[None,:])
        densities.append((density,xe,ye))
        plot_data[f'potential_{i}_{j}']=v.reshape(xx.shape);plot_data[f'x_{i}_{j}']=x;plot_data[f'y_{i}_{j}']=y
        plot_data[f'density_{i}_{j}']=density;plot_data[f'density_xedges_{i}_{j}']=xe;plot_data[f'density_yedges_{i}_{j}']=ye
    vmax=max(float(d.max()) for d,_,_ in densities)
    for k,(i,j) in enumerate(pairs):
        xx,yy=grids[k];v=energies[k]
        contour=axes[0,k].contourf(xx,yy,v,levels=np.linspace(0,3000,31),cmap='viridis',extend='max')
        axes[0,k].contour(xx,yy,v,levels=[100,300,600,1200,2400],colors='white',linewidths=.35,alpha=.65)
        other=({0,1,2}-{i,j}).pop();on_plane=np.abs(source['q'][:,other])<1e-10
        points=source['q'][on_plane]
        axes[0,k].scatter(points[:,i],points[:,j],s=5,facecolor='white',edgecolor='#203142',linewidth=.3,zorder=4)
        d,xe,ye=densities[k];image=axes[1,k].pcolormesh(xe,ye,d.T,cmap='magma',norm=PowerNorm(.5,vmin=0,vmax=vmax),rasterized=True)
        for row in range(2):
            axes[row,k].set(xlim=(-extent[i],extent[i]),ylim=(-extent[j],extent[j]),xlabel=fr'$q_{{{numbers[i]}}}$',ylabel=fr'$q_{{{numbers[j]}}}$')
            axes[row,k].text(.03,.96,f'({chr(97+row*3+k)})',transform=axes[row,k].transAxes,va='top',fontweight='bold',color='white',bbox=dict(facecolor='#243E59',alpha=.7,pad=2,edgecolor='none'))
        axes[0,k].set_title(fr'$q_{{{numbers[other]}}}=0$ section')
        axes[1,k].set_title(fr'Marginal over $q_{{{numbers[other]}}}$')
    fig.colorbar(contour,ax=list(axes[0]),fraction=.035,pad=.02,label=r'Relaxed BO energy / cm$^{-1}$')
    fig.colorbar(image,ax=list(axes[1]),fraction=.035,pad=.02,label='Normalized marginal density')
    finish(fig,'FAM_3LAM_landscape')
    levels={};absolute={};strengths={}
    fig,ax=plt.subplots(figsize=(7.1,3.45),layout='constrained')
    for i,label in enumerate(LABELS):
        folder=BASE/'adiabatic_3D/isotopes'/label/'Sbig_k4'
        ir=json.loads((folder/'IR_active.json').read_text());e=np.r_[0,ir['gaps_cm'][:9]]
        levels[label]=e.tolist();strengths[label]=ir['strengths_au2']
        absolute[label]=json.loads((folder/'results.json').read_text())[-1]['ground_energy_cm']
        for n,value in enumerate(e):
            ax.plot([i-.28,i+.28],[value,value],color=COLORS[i],lw=1.5)
            if i==0:ax.text(i-.34,value,str(n),va='center',ha='right',fontsize=7,color='#526273')
        ax.text(i,1460,f'$E_0={absolute[label]:.1f}$',ha='center',fontsize=7,color=COLORS[i])
    ax.axhline(0,color='#89919A',lw=.5,ls=':');ax.set(xticks=range(5),xticklabels=NAMES,xlim=(-.6,4.6),ylim=(-40,1540),ylabel=r'$E_n-E_0$ / cm$^{-1}$')
    ax.set_title('Coupled three-mode levels of formamide isotopologues',loc='left',pad=12,fontsize=9)
    finish(fig,'FAM_3LAM_levels')
    configs=[('2D, strict','DVR2D_VAD_planar_control',True),('3D, strict','DVR3D_VAD_planar',True),
        ('3D, w1','DVR3D_VAD_planar_relaxed_w1',True),('3D, w10','DVR3D_VAD_planar_relaxed_w10',True),
        ('3D, w100','DVR3D_VAD_planar_relaxed_w100',True),('3D, w1000','DVR3D_VAD_planar_relaxed_w1000',True)]
    summaries={name:json.loads((ROOT/'full_geometry_refinement_fits'/tag/'fixed_hyperfine/summary.json').read_text()) for name,tag,_ in configs}
    fig,(left,right)=plt.subplots(1,2,figsize=(7.1,3.4),gridspec_kw={'width_ratios':[.85,1.4]},layout='constrained')
    data=json.loads((ROOT/'joint_geometry_spectrum/input.json').read_text());nerd=np.array(data['reference_A'])
    raw=json.loads((ROOT/'full_geometry_refinement_fits/DVR3D_VAD_planar_relaxed_w1000/fixed_hyperfine/result.json').read_text())
    xyz=np.array(raw['physical_parameterization']['coordinates_angstrom']);a=xyz-xyz.mean(0);b=nerd-nerd.mean(0)
    u,_,vt=np.linalg.svd(a.T@b);aligned=a@(u@np.diag([1,1,np.linalg.det(u@vt)])@vt)+nerd.mean(0)
    for i,j in ((0,1),(0,2),(0,3),(2,4),(2,5)):left.plot(nerd[[i,j],0],nerd[[i,j],1],color='#8996A2',lw=1.5,zorder=1)
    colors=['#4D5661','#BD5850','#477C9E','#CED5DA','#CED5DA','#CED5DA']
    left.scatter(nerd[:,0],nerd[:,1],s=[90,100,100,45,45,45],c=colors,edgecolor='white',lw=.6,zorder=3)
    for i,(start,end) in enumerate(zip(nerd,nerd+20*(aligned-nerd))):
        left.annotate('',xy=end[:2],xytext=start[:2],arrowprops=dict(arrowstyle='->',color='#C47C24',lw=1.1),zorder=4)
        direction=start[:2]-nerd.mean(0)[:2];direction/=np.linalg.norm(direction)
        pos=start[:2]+.22*direction;left.text(*pos,f'{data["atoms"][i]}$_{i+1}$',ha='center',va='center',fontsize=8)
    left.set_xlim(nerd[:,0].min()-.45,nerd[:,0].max()+.45);left.set_ylim(nerd[:,1].min()-.55,nerd[:,1].max()+.65)
    left.set_aspect('equal');left.axis('off');left.set_title('(a) Planar geometry: SE - NERD',loc='left',fontsize=8)
    left.text(.5,-.02,'Displacement arrows magnified 20 times',transform=left.transAxes,ha='center',fontsize=7)
    x=np.arange(len(configs));parent_values=[summaries[name]['parent_RMS_MHz'] for name,_,_ in configs];all_values=[summaries[name]['RMS_MHz'] for name,_,_ in configs]
    right.axvspan(4.55,5.45,color='#DDEDE7',zorder=0)
    right.bar(x-.17,parent_values,width=.32,color='#C47C24',label='Parent lines');right.bar(x+.17,all_values,width=.32,color='#243E59',label='All 60 lines')
    right.set(yscale='log',ylabel='Unweighted line RMS / MHz',xticks=x,xticklabels=['2D\nstrict','3D\nstrict','3D\n1','3D\n10','3D\n100','3D\n1000'],ylim=(.003,10))
    right.set_xlabel('Model / parent objective multiplier');right.legend(frameon=False,fontsize=7,loc='upper right');right.grid(axis='y',which='major',alpha=.16)
    right.set_title('(b) Planar fits and parent priority',loc='left',fontsize=8)
    finish(fig,'FAM_3LAM_structure_fit')
    rows=[]
    for row in fit['geometry_parameters']:
        kind=row['kind'];delta=row['delta_from_NERD']*(1000 if kind=='bond' else 1)
        unit=r'm\AA' if kind=='bond' else r'deg'
        rows.append([r'$'+row['label']+r'$',f"{row['NERD']:.6f}" if kind=='bond' else f"{row['NERD']:.3f}",f"{row['SE']:.6f}" if kind=='bond' else f"{row['SE']:.3f}",f'{delta:+.3f}',unit,r'\textemdash'])
    table('FAM_3LAM_geometry.tex','Isolated formamide: NERD and the adopted planar SE geometry (parent weight 1000). Bond values are in \\AA; angles and dihedrals are in degrees. The deviation column uses m\\AA{} for bonds and degrees otherwise.','tab:fam3geometry','lrrrlc',r'Parameter & NERD & SE & $\delta$ & Unit of $\delta$ & $u_{\rm phys}$',rows,
        r'Atom labels: C$_1$, O$_2$, N$_3$, formyl H$_4$, syn H$_5$ and anti H$_6$. The 15 listed primitives have nine independent planar degrees of freedom. Dihedral deviations use the shortest periodic branch. A dash means that a physical SE standard uncertainty has not been assigned; it is not zero. Predicate widths (0.003~\AA{}, $0.5^\circ$) are not structural standard errors.')
    rows=[]
    for i,label in enumerate(LABELS):rows.append([LATEX_NAMES[i]]+[f'{v:.6f}' for v in selected['DeltaVib_MHz'][label]])
    table('FAM_3LAM_deltavib.tex',r'Isolated formamide: isotope-specific hybrid corrections $\Delta X=X_0-X_e$ (MHz), using the matched three-LAM replacement.','tab:fam3delta','lrrr',r'Species & $\Delta A$ & $\Delta B$ & $\Delta C$',rows,
        'The three-mode counterterm and the mixed harmonic counterterm are subtracted separately; see Eq.~\\eqref{eq:fam3hybrid}. The original 12-mode electronic field is retained in every isotope transformation.')
    rows=[]
    for name,tag,_ in configs:
        s=summaries[name];strict='strict' in name;w=1 if strict else int(name.split('w')[1]);rows.append([name.replace(', ',': '),'2 / 0.3' if strict else '3 / 0.5',str(w),f"{s['RMS_MHz']:.6f}",f"{s['parent_RMS_MHz']*1000:.3f}"])
    table('FAM_3LAM_fits.tex','Planar isolated-formamide fit controls. All entries use the 60 SI lines and fixed published hyperfine and quartic terms. RMS values are unweighted, irrespective of objective priority.','tab:fam3fits','llrrr',r'Model & Limits (m\AA/deg) & $w_p$ & All RMS (MHz) & Parent RMS (kHz)',rows,
        r'The first two rows compare the archived 2D model and the 3D model at the same strict limits and unit parent weight. Remaining rows use broader predicates and increasing parent priority. These are reported converged fits from the archived starts, not a proof of a global optimum. The 2D and 3D calculations also differ in their explicitly documented transverse-response approximations.')
    rows=[]
    for i,label in enumerate(LABELS):
        s=assembly['rows'][label];rows.append([LATEX_NAMES[i],f"{fit['per_isotope_RMS_MHz'][label]:.6f}"]+[f'{1000*s[k]:.3f}' for k in ('maximum_mesh_extrapolation_change_MHz','maximum_domain_change_MHz','maximum_state80_to120_change_MHz')])
    table('FAM_3LAM_controls.tex',r'Isotope-resolved line residuals for the adopted $w_p=1000$ fit, and observed numerical changes in rotational tensors (largest absolute Cartesian tensor entry).','tab:fam3controls','lrrrr',r'Species & Line RMS (MHz) & Mesh (kHz) & Domain (kHz) & 80--120 states (kHz)',rows,
        r'Mesh means the last $h^2$-only to $h^2+h^4$-removed extrapolation change. Domain compares two independently extrapolated domains. Four species exceed the original 10~kHz gate in at least one control; the achieved maximum is 12.199~kHz. These observed changes are not statistical confidence intervals or bounds on physical model error.')
    rows=[[str(n)]+[f'{levels[label][n]:.2f}' for label in LABELS] for n in range(10)]
    table('FAM_3LAM_levels.tex',r'Ten lowest coupled three-LAM levels relative to each isotopologue ground state (cm$^{-1}$), evaluated on the larger-domain finest grid with isotope-specific transverse ZPE.','tab:fam3levels','rrrrrr',r'$n$ & Parent & $^{13}$C & $^{15}$N & D$_5$ & D$_6$',rows,
        r'The integer $n$ is an energy-order index, not an uncoupled normal-mode assignment. These are reduced-model vibrational levels, not a complete anharmonic IR line list.')
    save('data/levels.json',dict(gaps_cm=levels,ground_energy_cm=absolute,scope='Larger-domain finest-grid three-LAM VAD energies; no extrapolation of vibrational energies claimed'))
    save('data/fit_controls.json',summaries);save('data/selected_result.json',selected)
    save('data/numerical_controls.json',assembly);np.savez_compressed(OUT/'data/figure_arrays.npz',**plot_data)
    paths=[BASE/'analytic_fit_lowenergy/selected_potential.json',BASE/'adiabatic_3D/bath_model.json',BASE/'adiabatic_3D/preparation.json',BASE/'native_modal_source_3D.npz',BASE/'adiabatic_3D/parity_Sbig_k4.json',ROOT/'joint_geometry_spectrum/input.json',ROOT/'isotope_fields/parent_cartesian_field.npz']
    for label in LABELS:paths += [BASE/'adiabatic_3D'/f'ZPE_{label}.json',BASE/'adiabatic_3D/isotopes'/label/'Sbig_k4/IR_active.json']
    manifest={}
    for path in paths:
        name=str(path.relative_to(ROOT)).replace('/','__');shutil.copy2(path,OUT/'data'/name);manifest[name]=dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    save('data/provenance.json',dict(files=manifest,figure_driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_QM_jobs=0,new_DVR_jobs=0))
    print(json.dumps(dict(output=str(OUT),figures=3,tables=5,new_QM_jobs=0,new_DVR_jobs=0)),flush=True)


if __name__=='__main__':main()
