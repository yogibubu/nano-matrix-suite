"""Fixed published solute sites with rigid TIP3P-FB water.

This owner retains the demonstrated electrostatics, mixing rules and boundary
model. Optional selected-pair replacements are supplied by ARCHITECT/ZAFF;
external-bisector virtual-site forces are pulled back to physical atoms.
"""
import numpy as np
from matrix_mifune.cartesian import AnalyticEvaluation
from matrix_mifune.zaff_water import Tip3pFbMifuneEvaluator
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR

class FixedSoluteTIP3PFB:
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
        # ARCHITECT supplies qualified pair replacements; ZAFF evaluates only
        # V_new - V_parent, preserving water-water and all Coulomb terms.
        from matrix_zaff.selected_pair import SelectedPairReplacement
        self.pair_replacements=tuple(SelectedPairReplacement.from_fit(
            record,self.ncore+3*np.arange(water_count))
            for record in parameters.get('water_contact_pair_fits',()))
        if len({term.site_index for term in self.pair_replacements})!=len(self.pair_replacements):
            raise ValueError('A selected solute site cannot be replaced twice')
        if any(term.site_index>=self.ncore for term in self.pair_replacements):
            raise ValueError('Water-contact replacements require a solute site')
        self._pair_parent_checked=False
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
        if not self._pair_parent_checked:
            # Defer this check until subclasses have installed their published
            # mixing rule. A pyridine lone-pair site has zero parent LJ energy.
            for term in self.pair_replacements:
                i=term.site_index;rm=float(self.cross_rmin[i,0]);ep=float(self.cross_epsilon[i,0])
                for distance in (term.parent.reference*.9,term.parent.reference,term.parent.reference*1.1):
                    ratio6=(rm/distance)**6
                    if abs(term.parent.energy(distance)-ep*(ratio6*ratio6-2*ratio6))>1e-10:
                        raise ValueError('Selected-pair parent differs from the current MD field')
            self._pair_parent_checked=True
        for term in self.pair_replacements:
            correction,derivative=term.energy_gradient(xyz)
            elj+=correction;gradient+=derivative
        return ec,elj,gradient

    def interaction_energy_gradient(self,coordinates_bohr):
        """Isolated cross interaction, excluding water self and confinement."""
        xyz=np.asarray(coordinates_bohr,dtype=float)
        if xyz.shape!=(self.ncore+3*self.water.water_count,3) or not np.isfinite(xyz).all():
            raise ValueError('Wrong atom map or nonfinite coordinates')
        ec,elj,gradient=self.cross_energy_gradient(xyz)
        return AnalyticEvaluation(float(ec+elj),gradient)

    def energy_gradient(self,coordinates_bohr):
        xyz=np.asarray(coordinates_bohr,dtype=float);n=self.ncore
        if xyz.shape!=(n+3*self.water.water_count,3) or not np.isfinite(xyz).all():raise ValueError('Wrong atom map or nonfinite coordinates')
        w=self.water.energy_gradient(xyz[n:],include_reaction_field=False);ec,elj,g=self.cross_energy_gradient(xyz);g[n:]+=w.gradient_hartree_per_bohr
        ef,gf=self.water.reaction_field.reaction_energy_gradient(xyz,np.r_[self.q,self.water.charges])
        g+=gf;total=float(w.energy_hartree+ec+elj+ef)
        self.last_components_hartree=dict(water_without_cpcm=float(w.energy_hartree),solute_water_coulomb=ec,solute_water_lj=elj,whole_system_cpcm=float(ef),total=total)
        return AnalyticEvaluation(total,g)


from copy import deepcopy
import numpy as np
from matrix_mifune.cartesian import AnalyticEvaluation
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR

class FixedVirtualSiteTIP3PFB(FixedSoluteTIP3PFB):
    def __init__(self,parameters,axes_angstrom,water_count,**kwargs):
        atoms=parameters['solute_atoms'];self.physical_atom_count=len(atoms)
        self.vs=parameters['virtual_site']
        augmented=deepcopy(parameters);augmented['solute_atoms'].append(dict(element='X',charge_e=self.vs['charge_e'],rmin_half_angstrom=0.,epsilon_kcal_mol=0.))
        super().__init__(augmented,axes_angstrom,water_count,**kwargs)
        # OPLS-AA uses geometric sigma and epsilon. The base owner already
        # uses geometric epsilon; replace its arithmetic contact radius.
        self.cross_rmin=np.sqrt(2*self.r[:,None]*self.water.sigma_bohr*2**(1/6))

    def virtual_site(self,core):
        n,c1,c2=self.vs['defining_atoms_zero_based'];v=2*core[n]-core[c1]-core[c2];length=np.linalg.norm(v)
        if length<1e-10:raise ValueError('Undefined pyridine lone-pair bisector')
        u=v/length;distance=self.vs['distance_angstrom']*ANGSTROM_TO_BOHR
        jac=distance*(np.eye(3)-np.outer(u,u))/length
        return core[n]+distance*u,(n,c1,c2),(np.eye(3)+2*jac,-jac,-jac)

    def energy_gradient(self,coordinates_bohr):
        return self._physical_evaluation(coordinates_bohr,interaction_only=False)

    def interaction_energy_gradient(self,coordinates_bohr):
        return self._physical_evaluation(coordinates_bohr,interaction_only=True)

    def _physical_evaluation(self,coordinates_bohr,*,interaction_only):
        xyz=np.asarray(coordinates_bohr,dtype=float);n=self.physical_atom_count
        if xyz.shape!=(n+3*self.water.water_count,3):raise ValueError('Physical pyridine/water atom map required')
        site,parents,jac=self.virtual_site(xyz[:n]);aug=np.vstack([xyz[:n],site,xyz[n:]])
        value=(super().interaction_energy_gradient(aug) if interaction_only else super().energy_gradient(aug));g=value.gradient_hartree_per_bohr
        physical=np.vstack([g[:n],g[n+1:]])
        for parent,j in zip(parents,jac):physical[parent]+=j.T@g[n]
        return AnalyticEvaluation(value.energy_hartree,physical)
