"""Published indole nonbonded sites with native rigid TIP3P-FB water.

Composition follows the demonstrated fixed-saccharin/water implementation:
water-only CPCM is replaced by whole-system CPCM, once. Indole internal
energy is a constant for this fixed-solute calculation and is omitted.
"""
import numpy as np
from matrix_mifune.cartesian import AnalyticEvaluation
from matrix_mifune.zaff_water import Tip3pFbMifuneEvaluator
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR

class FixedIndoleWater:
    def __init__(self, parameters, axes_angstrom, water_count, *, require_fmm=True, electrostatic_backend='fmm'):
        atoms=parameters['solute_atoms'];self.ncore=len(atoms)
        self.q=np.array([a['charge_e'] for a in atoms]);assert abs(self.q.sum())<1e-8
        self.r=np.array([a['rmin_half_angstrom'] for a in atoms])*ANGSTROM_TO_BOHR
        self.eps=np.array([a['epsilon_kcal_mol'] for a in atoms])/627.5094740631
        self.water=Tip3pFbMifuneEvaluator(water_count,np.array(axes_angstrom),require_fmm_for_large_systems=require_fmm)
        if electrostatic_backend in {'mps','cuda','cpu-float32'}:
            from matrix_mifune.gpu import TorchPointChargeElectrostaticOperator
            self.water.electrostatics=TorchPointChargeElectrostaticOperator(self.water.charges,device='cpu' if electrostatic_backend=='cpu-float32' else electrostatic_backend)
        elif electrostatic_backend!='fmm':raise ValueError('Unknown qualified electrostatic backend')
        self.cross_rmin=self.r[:,None]+self.water.sigma_bohr*2**(1/6)/2
        self.cross_epsilon=np.sqrt(self.eps[:,None]*self.water.epsilon_hartree)
        self.last_components_hartree={}

    @property
    def mifune_capabilities(self):return self.water.mifune_capabilities

    def cross_energy_gradient(self,xyz):
        xyz=np.asarray(xyz);n=self.ncore;core,bath=xyz[:n],xyz[n:];gradient=np.zeros_like(xyz)
        delta=core[:,None,:]-bath[None,:,:];r=np.linalg.norm(delta,axis=2)
        if r.min()<1e-8:raise ValueError('Coincident solute/water sites')
        qq=self.q[:,None]*self.water.charges[None,:];ec=float(np.sum(qq/r));g=-qq[:,:,None]*delta/r[:,:,None]**3
        gradient[:n]+=g.sum(axis=1);gradient[n:]-=g.sum(axis=0)
        delta=core[:,None,:]-bath[None,0::3,:];r=np.linalg.norm(delta,axis=2);v6=(self.cross_rmin/r)**6
        elj=float(np.sum(self.cross_epsilon*(v6*v6-2*v6)));dr=12*self.cross_epsilon*(v6-v6*v6)/r
        g=dr[:,:,None]*delta/r[:,:,None];gradient[:n]+=g.sum(axis=1);gradient[n::3]-=g.sum(axis=0)
        return ec,elj,gradient

    def energy_gradient(self,coordinates_bohr):
        xyz=np.asarray(coordinates_bohr,dtype=float);n=self.ncore
        if xyz.shape!=(n+3*self.water.water_count,3) or not np.isfinite(xyz).all():raise ValueError('Wrong atom map or nonfinite coordinates')
        w=self.water.energy_gradient(xyz[n:],include_reaction_field=False);ec,elj,g=self.cross_energy_gradient(xyz);g[n:]+=w.gradient_hartree_per_bohr
        ef,gf=self.water.reaction_field.reaction_energy_gradient(xyz,np.r_[self.q,self.water.charges])
        g+=gf;total=float(w.energy_hartree+ec+elj+ef)
        self.last_components_hartree=dict(water_without_cpcm=float(w.energy_hartree),solute_water_coulomb=ec,solute_water_lj=elj,whole_system_cpcm=float(ef),total=total)
        return AnalyticEvaluation(total,g)
