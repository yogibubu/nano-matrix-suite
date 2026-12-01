#!/usr/bin/env python3
"""Translate the published DEGAUSS-3p O--O curve, retaining its minimum exactly."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from matrix_zaff.radial import DoubleExponentialPotential,ExpPEPotential


def fit_record(record):
    p=record['published_parameters']
    source=DoubleExponentialPotential(p['oxygen_epsilon_kcal_per_mol'],p['oxygen_rmin_angstrom'],p['repulsive_exponent'],p['attractive_exponent'])
    x=np.linspace(.8,5.,400);r=x*source.r_min
    def values(potential, grid):
        return np.array([[v.energy,v.first] for v in (potential.derivatives(float(z)) for z in grid)])
    target=values(source,r)
    scale=np.array([1.,source.r_min])/source.epsilon
    weights=1/(1+abs(target[:,0])/source.epsilon)
    def objective(alpha):
        fit=ExpPEPotential(source.epsilon,source.r_min,float(alpha))
        residual=(values(fit,r)-target)*scale*weights[:,None]*[1.,.1]
        return float(np.mean(residual**2))
    opt=minimize_scalar(objective,bounds=(6.,30.),method='bounded',options={'xatol':1e-11})
    if not opt.success:raise RuntimeError(opt.message)
    fitted=ExpPEPotential(source.epsilon,source.r_min,float(opt.x))
    output=dict(source_doi=record['source_doi'],exppe_parameters=dict(epsilon=fitted.epsilon,r_min=fitted.r_min,alpha=fitted.alpha),
                objective='mean squared normalized energy and 0.1*normalized force, weighted by 1/(1+|V_source|/epsilon)',
                training_points=400,validation_points=399,scaled_fit_domain=[.8,5.],minimum_depth_fixed=True,minimum_position_fixed=True)
    for name,grid in [('training',r),('validation',(x[:-1]+np.diff(x)/2)*source.r_min)]:
        a=values(source,grid);b=values(fitted,grid);error=b-a
        output[name]=dict(energy_rms_kcal_mol=float(np.sqrt(np.mean(error[:,0]**2))),energy_max_kcal_mol=float(np.max(abs(error[:,0]))),
            force_rms_kcal_mol_angstrom=float(np.sqrt(np.mean(error[:,1]**2))),force_max_kcal_mol_angstrom=float(np.max(abs(error[:,1]))))
    source_min=source.derivatives(source.r_min);fit_min=fitted.derivatives(source.r_min)
    output['minimum']=dict(energy_error_kcal_mol=fit_min.energy-source_min.energy,first_derivative_kcal_mol_angstrom=fit_min.first,
        source_curvature_kcal_mol_angstrom2=source_min.second,exppe_curvature_kcal_mol_angstrom2=fit_min.second)
    grid=np.linspace(.8,2.,401)*source.r_min
    output['plot']={'r_angstrom':grid.tolist(),'source_kcal_mol':values(source,grid)[:,0].tolist(),'exppe_kcal_mol':values(fitted,grid)[:,0].tolist()}
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--update-record',action='store_true')
    args=p.parse_args();record=json.loads(args.record.read_text());out=fit_record(record)
    out['source_record_sha256']=hashlib.sha256(args.record.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(out,indent=2)+'\n')
    if args.update_record:
        record['exppe_parameters']=out['exppe_parameters'];args.record.write_text(json.dumps(record,indent=2)+'\n')
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,(ax,bx)=plt.subplots(2,1,figsize=(6.0,4.8),sharex=True,gridspec_kw={'height_ratios':[2,1]},layout='constrained')
        q=out['plot'];r=np.array(q['r_angstrom']);a=np.array(q['source_kcal_mol']);b=np.array(q['exppe_kcal_mol'])
        ax.plot(r,a,color='#202e3b',label='DEGAUSS-3p double exponential');ax.plot(r,b,'--',color='#c17d3c',label='ZAFF Exp-PE translation')
        ax.set_ylabel('O–O potential / kcal mol$^{-1}$');ax.legend(frameon=False,fontsize=8)
        bx.plot(r,b-a,color='#397f89');bx.axhline(0,color='gray',lw=.6);bx.set_ylabel('Difference / kcal mol$^{-1}$');bx.set_xlabel('O–O distance / Å')
        for a in (ax,bx):a.spines[['top','right']].set_visible(False)
        fig.savefig(args.output.with_suffix('.pdf'));fig.savefig(args.output.with_suffix('.png'),dpi=160)
    except ImportError:pass


if __name__=='__main__':main()
