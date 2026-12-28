"""General dense SCC density guesses and optional spin-aware SCF recovery.

These routines prepare guesses, not certified finite-temperature states. The
calculator must always perform its unchanged final canonical SCC checks.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from .scc import fermi_occupations, spin_fermi_occupations


def seed_dense_density(calculator, coordinates_bohr, density, *, preserve_orbital_metadata=False,
                       overlap=None, fock_hartree=None):
    """Install a density guess with the metric/orbital cache needed for reuse.

    No SCF is performed. The core orbital energies are auxiliary initial-guess
    metadata, not reported electronic results. Existing converged checkpoints
    should be restored directly, preserving all their stored fields. Supplying
    the retained overlap and Fock avoids rebuilding or mutating the active
    electronic model while preparing a native recovery guess.
    """
    xyz=np.asarray(coordinates_bohr,dtype=float);p=np.asarray(density,dtype=float)
    if overlap is None:
        model=calculator._model(xyz);overlap,core=model[1],model[4]
    else:
        overlap=np.asarray(overlap,dtype=float);core=None
        if overlap.ndim!=2 or overlap.shape[0]!=overlap.shape[1] or not np.isfinite(overlap).all():
            raise ValueError('Retained overlap must be a finite square matrix')
        if not np.allclose(overlap,overlap.T,rtol=0,atol=1e-12):
            raise ValueError('Retained overlap must be symmetric')
    if p.shape!=overlap.shape or not np.isfinite(p).all():
        raise ValueError('Density guess must match the finite AO overlap matrix')
    if not np.allclose(p,p.T,rtol=0,atol=1e-10):raise ValueError('Density guess must be symmetric')
    electrons=int(round(sum(calculator._valence)-calculator.charge))
    if abs(np.sum(p*overlap)-electrons)>1e-6:raise ValueError('Density guess has the wrong electron count')
    values,vectors=eigh(overlap,check_finite=False)
    if values.min()<=0:raise ValueError('Density guess requires a positive overlap metric')
    root=(vectors*np.sqrt(values))@vectors.T
    energies=getattr(calculator,'_previous_orbital_energies',None) if preserve_orbital_metadata else None
    occupations=getattr(calculator,'_previous_occupations',None) if preserve_orbital_metadata else None
    if energies is None or occupations is None:
        matrix=core if fock_hartree is None else np.asarray(fock_hartree,dtype=float)
        if matrix is None or matrix.shape!=overlap.shape or not np.isfinite(matrix).all():
            raise ValueError('Retained metric requires a matching Fock or cached orbital metadata')
        if not np.allclose(matrix,matrix.T,rtol=0,atol=1e-10):
            raise ValueError('Seed Fock must be symmetric')
        energies=eigh(matrix,overlap,eigvals_only=True,check_finite=False)
        multiplicity=getattr(calculator,'multiplicity',1)
        if multiplicity == 1:
            occupations=fermi_occupations(energies,electrons,temperature_kelvin=calculator.temperature_kelvin)
        else:
            alpha,beta=spin_fermi_occupations(energies,electrons,
                multiplicity=multiplicity,temperature_kelvin=calculator.temperature_kelvin)
            occupations=alpha+beta
    calculator._previous_density=p.copy()
    calculator._previous_orthogonal_density=root@p@root
    calculator._previous_coordinates_bohr=xyz.copy()
    calculator._previous_orbital_energies=energies
    calculator._previous_occupations=occupations.copy()


@dataclass(frozen=True)
class DensityGuessResult:
    density: np.ndarray
    energy_hartree: float
    converged: bool
    iterations: int


def augmented_hessian_density_guess(overlap, initial_density, electrons,
        fock_and_energy, *, fock_response=None, maximum_cycles=300,
        maximum_step=.01, energy_tolerance=1e-10, gradient_tolerance=1e-6,
        checkpoint=None, progress=None):
    """Use the existing PySCF augmented-Hessian optimizer on a native functional.

    Only the numerical optimizer is taken from PySCF. Every energy, Fock matrix
    and response action is supplied by the caller's unchanged functional. If an
    analytic Fock response is unavailable, a centered directional derivative is
    used. The auxiliary integer-occupation solution is a density guess; a final
    native SCC calculation at the requested temperature is mandatory.
    """
    from pyscf import gto,scf
    s=np.asarray(overlap,dtype=float);p=np.asarray(initial_density,dtype=float)
    if s.ndim!=2 or s.shape[0]!=s.shape[1] or p.shape!=s.shape:
        raise ValueError('Overlap and density require the same square AO shape')
    if not np.isfinite(s).all() or not np.isfinite(p).all():raise ValueError('SCF inputs must be finite')
    if not np.allclose(s,s.T,atol=1e-12,rtol=0) or not np.allclose(p,p.T,atol=1e-10,rtol=0):
        raise ValueError('Overlap and density must be symmetric')
    if electrons%2 or not 0<electrons<2*len(s):raise ValueError('Require a restricted even-electron reference')
    if maximum_cycles<1 or maximum_step<=0 or energy_tolerance<=0 or gradient_tolerance<=0:
        raise ValueError('SCF controls must be positive')
    values,vectors=eigh(s)
    if values.min()<=0:raise ValueError('Overlap must be positive definite')
    x=(vectors/np.sqrt(values))@vectors.T;root=(vectors*np.sqrt(values))@vectors.T
    _,natural=eigh(root@p@root);coefficients=x@natural[:,::-1]
    occupations=np.r_[np.full(electrons//2,2.),np.zeros(len(s)-electrons//2)]
    # The molecule supplies bookkeeping only: no Gaussian integrals, XC
    # functional, nuclear energy or electronic operator is obtained from it.
    molecule=gto.M(verbose=0);molecule.nelectron=int(electrons);molecule.incore_anyway=True
    class NativeFunctional(scf.hf.RHF):
        def get_hcore(self,mol=None):return np.zeros_like(s)
        def get_ovlp(self,mol=None):return s
        def energy_nuc(self):return 0.
        def get_veff(self,mol=None,dm=None,dm_last=0,vhf_last=0,hermi=1):
            if dm is None:dm=self.make_rdm1()
            return fock_and_energy(np.asarray(dm,order='C'))[0]
        def energy_elec(self,dm=None,h1e=None,vhf=None):
            if dm is None:dm=self.make_rdm1()
            energy=fock_and_energy(np.asarray(dm,order='C'))[1]
            return energy,energy
        def gen_response(self,mo_coeff=None,mo_occ=None,**kwargs):
            reference=(mo_coeff*mo_occ)@mo_coeff.T
            def apply(direction):
                if fock_response is not None:return fock_response(reference,direction)
                norm=np.linalg.norm(direction)
                if norm<1e-16:return np.zeros_like(direction)
                step=1e-4/norm
                return (fock_and_energy(reference+step*direction)[0]
                        -fock_and_energy(reference-step*direction)[0])/(2*step)
            return apply
    mean_field=NativeFunctional(molecule)
    solver=mean_field.newton();solver.max_cycle=int(maximum_cycles)
    solver.max_cycle_inner=20;solver.max_stepsize=maximum_step
    solver.conv_tol=energy_tolerance;solver.conv_tol_grad=gradient_tolerance
    if checkpoint is not None:solver.chkfile=str(checkpoint)
    count=0
    def record(env):
        nonlocal count
        count+=1
        if progress is not None:progress(env)
    solver.callback=record
    solver.kernel(coefficients,occupations)
    return DensityGuessResult(solver.make_rdm1(),float(solver.e_tot),bool(solver.converged),count)


def augmented_hessian_spin_density_guess(overlap, initial_spin_density,
        spin_electrons, fock_and_energy, *, fock_response=None,
        maximum_cycles=200, maximum_step=.03, energy_tolerance=1e-10,
        gradient_tolerance=1e-6, checkpoint=None, progress=None):
    """Variational spin-orbital guess using the existing UHF AH optimizer.

    The supplied functional owns every energy, Fock and response operation.
    This integer-occupation minimization provides a guess; the final requested
    finite-temperature SCC criteria remain the qualification step.
    """
    from pyscf import gto, scf
    s = np.asarray(overlap, dtype=float)
    p = np.asarray(initial_spin_density, dtype=float)
    raw_counts = tuple(spin_electrons)
    if len(raw_counts)!=2 or any(not np.isfinite(value) or int(value)!=value for value in raw_counts):
        raise ValueError('Require two integer spin populations')
    counts = tuple(int(value) for value in raw_counts)
    if (s.ndim != 2 or s.shape[0] != s.shape[1]
            or p.shape != (2, len(s), len(s)) or len(counts) != 2
            or any(value<0 or value>len(s) for value in counts)
            or not np.isfinite(s).all() or not np.isfinite(p).all()
            or not np.allclose(s, s.T, atol=1e-12, rtol=0.)
            or not np.allclose(p, p.transpose(0, 2, 1), atol=1e-10, rtol=0.)):
        raise ValueError('Require a finite symmetric AO metric and two spin densities')
    if min(maximum_cycles, maximum_step, energy_tolerance, gradient_tolerance)<=0:
        raise ValueError('Augmented-Hessian controls must be positive')
    values, vectors = eigh(s)
    if values.min()<=0:
        raise ValueError('Overlap must be positive definite')
    inverse = (vectors/np.sqrt(values))@vectors.T
    root = (vectors*np.sqrt(values))@vectors.T
    coefficients, occupations = [], []
    for channel, count in zip(p, counts):
        _, natural = eigh(root@channel@root)
        coefficients.append(inverse@natural[:, ::-1])
        occupations.append(np.r_[np.ones(count), np.zeros(len(s)-count)])
    molecule = gto.M(verbose=0)
    molecule.nelectron, molecule.spin = sum(counts), counts[0]-counts[1]
    molecule.incore_anyway = True
    class NativeFunctional(scf.uhf.UHF):
        def get_hcore(self, mol=None):return np.zeros_like(s)
        def get_ovlp(self, mol=None):return s
        def energy_nuc(self):return 0.
        def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
            return fock_and_energy(self.make_rdm1() if dm is None else np.asarray(dm))[0]
        def energy_elec(self, dm=None, h1e=None, vhf=None):
            energy = fock_and_energy(self.make_rdm1() if dm is None else np.asarray(dm))[1]
            return energy, energy
        def gen_response(self, mo_coeff=None, mo_occ=None, **kwargs):
            reference = np.array([(c*o)@c.T for c, o in zip(mo_coeff, mo_occ)])
            def apply(direction):
                direction = np.asarray(direction)
                if fock_response is not None:
                    return fock_response(reference, direction)
                norm = np.linalg.norm(direction)
                if norm<1e-16:return np.zeros_like(direction)
                step = 1e-4/norm
                return (np.asarray(fock_and_energy(reference+step*direction)[0])
                        -np.asarray(fock_and_energy(reference-step*direction)[0]))/(2*step)
            return apply
    solver = NativeFunctional(molecule).newton()
    solver.max_cycle, solver.max_stepsize = int(maximum_cycles), maximum_step
    solver.max_cycle_inner = 20
    solver.conv_tol, solver.conv_tol_grad = energy_tolerance, gradient_tolerance
    if checkpoint is not None:solver.chkfile = str(checkpoint)
    cycles = []
    def record(env):
        cycles.append(1)
        if progress is not None:progress(env)
    solver.callback = record
    solver.kernel(np.asarray(coefficients), np.asarray(occupations))
    return DensityGuessResult(solver.make_rdm1(), float(solver.e_tot),
                              bool(solver.converged), len(cycles))


def newton_density_guess(overlap, initial_density, electrons, fock_and_energy, *,
        multiplicity=1, temperature_kelvin=0., density_tolerance=1e-8,
        maximum_cycles=30, fock_response=None, progress=None):
    """Prepare a spin-aware native SCC density guess with damped Newton steps.

    This reuses the established native density fixed-point algorithm. Every
    Fock/energy evaluation belongs to the caller's unchanged functional. A
    final native SCF with its original thresholds must qualify the guess.
    """
    from scipy.sparse.linalg import LinearOperator, gmres
    from .scc import BOLTZMANN_HARTREE_PER_KELVIN
    density=np.asarray(initial_density,dtype=float)
    temperature=float(temperature_kelvin)
    threshold=float(density_tolerance)
    if maximum_cycles<1 or threshold<=0 or temperature<0:
        raise ValueError('Invalid density-guess solver controls')
    overlap=np.asarray(overlap,dtype=float)
    if overlap.ndim!=2 or overlap.shape[0]!=overlap.shape[1] or density.shape!=overlap.shape:
        raise ValueError("Inconsistent density/overlap dimensions")
    if not np.isfinite(overlap).all() or not np.isfinite(density).all():
        raise ValueError("Density and overlap must be finite")
    if not np.allclose(overlap,overlap.T,rtol=0,atol=1e-12) or not np.allclose(density,density.T,rtol=0,atol=1e-10):
        raise ValueError('Density and overlap must be symmetric')
    if abs(np.sum(overlap*density)-electrons)>1e-6:
        raise ValueError('Density guess has the wrong electron count')
    n=len(overlap)
    left,right=np.triu_indices(n)
    off=left!=right
    chol=np.linalg.cholesky(overlap)
    orth=np.linalg.solve(chol.T,np.eye(n))
    inverse=chol.T
    thermal=temperature*BOLTZMANN_HARTREE_PER_KELVIN

    def pack(a):
        return a[left,right]*np.where(off,np.sqrt(2.),1.)
    def unpack(v):
        a=np.zeros((n,n))
        a[left,right]=v/np.where(off,np.sqrt(2.),1.)
        a[right,left]=a[left,right]
        return a

    def step(p):
        ao=orth@p@orth.T
        f,e=fock_and_energy(ao)
        f=f.copy()
        eps,c=eigh(orth.T@f@orth)
        alpha,beta=spin_fermi_occupations(eps,electrons,multiplicity=multiplicity,temperature_kelvin=temperature)
        val=(c*(alpha+beta))@c.T
        return val-p,e,f,eps,c,alpha,beta

    p=inverse@density@inverse.T
    for cycle in range(1,maximum_cycles+1):
        res,energy,f,eps,c,alpha,beta=step(p)
        actual=np.max(np.abs(orth@res@orth.T))
        if progress is not None:progress(cycle,actual)
        if actual<threshold:
            return DensityGuessResult(orth@p@orth.T,float(energy),True,cycle)
        ao=orth@p@orth.T
        co=orth@c
        w=alpha+beta
        de=eps[:,None]-eps[None,:]
        df=w[:,None]-w[None,:]
        matrix=np.divide(df,de,out=np.zeros_like(df),where=abs(de)>1e-10)
        derivatives=np.array([alpha*(1-alpha),beta*(1-beta)])/thermal if thermal>0 else np.zeros((2,n))
        derivative=derivatives.sum(axis=0)
        nearly=abs(de)<=1e-10
        matrix[nearly]=(-.5*(derivative[:,None]+derivative[None,:]))[nearly]
        np.fill_diagonal(matrix,0.)
        scale=1e-5
        def apply(vec):
            pp=unpack(vec)
            dp=orth@pp@orth.T
            h=scale/max(np.linalg.norm(dp),1e-8)
            if fock_response is None:
                plus=fock_and_energy(ao+h*dp)[0].copy()
                minus=fock_and_energy(ao-h*dp)[0].copy()
                dfock=(plus-minus)/(2*h)
            else:dfock=fock_response(ao,dp)
            fock_mo=co.T@dfock@co
            p_mo=matrix*fock_mo
            diag=np.diag(fock_mo)
            d=np.zeros(n)
            for spin in derivatives:
                if np.sum(spin)>1e-15:
                    d += spin*(np.dot(spin,diag)/sum(spin)-diag)
            np.fill_diagonal(p_mo,d)
            return pack(c@p_mo@c.T-pp)
        operator=LinearOperator((len(left),len(left)),matvec=apply,dtype=float)
        delta,info=gmres(operator,-pack(res),rtol=0.005,atol=1e-12,restart=40,maxiter=4)
        control=np.linalg.norm(res)
        direction=unpack(delta)
        for k in range(9):
            cand=p+2.**-k*direction
            if np.linalg.norm(step(cand)[0])<control:
                p=cand
                break
        else:
            raise RuntimeError(f"Native SCC Newton stalled at {temperature:g} K, residual {actual:g}, GMRES {info}")
    raise RuntimeError(f"Native SCC Newton exceeded iterations at {temperature:g} K, residual {actual:g}")


def recover_native_density_guess(calculator, result, *, temperatures=None,
        density_tolerance=1e-8, maximum_cycles=30, progress=None):
    """Recover a native SCC guess without rebuilding its active Hamiltonian.

    The retained metric is essential for custom Hamiltonian profiles: calling
    the geometry/model builder can replace the native context's core operator.
    Spin and target electronic temperature are obtained from the calculator.
    A final ordinary native SCF with ``temperature_homotopy=False`` must verify
    the installed guess using the calculator's unchanged convergence criteria.
    """
    state=result.orbital_state
    context=getattr(calculator,'_active_native_context',None)
    if state is None or context is None:
        raise ValueError('Recovery requires retained orbitals and an active native context')
    if tuple(state.atomic_numbers)!=tuple(calculator.atomic_numbers):
        raise ValueError('Retained state and native calculator use different atoms')
    target=float(calculator.temperature_kelvin)
    schedule=(max(3000.,target),max(1000.,target),target) if temperatures is None else tuple(temperatures)
    if not schedule or schedule[-1]!=target or not np.isfinite(schedule).all() or min(schedule)<0:
        raise ValueError('Temperature schedule must end at the unchanged target temperature')
    density=np.array(result.density,copy=True)
    cycles=0
    for index,temperature in enumerate(schedule):
        if index and temperature==schedule[index-1]:continue
        guess=newton_density_guess(state.overlap,density,state.electron_count,
            context.scf_state_fock,multiplicity=calculator.multiplicity,
            temperature_kelvin=temperature,density_tolerance=density_tolerance,
            maximum_cycles=maximum_cycles,
            progress=None if progress is None else lambda i,r,t=temperature:progress(t,i,r))
        density=guess.density;cycles+=guess.iterations
    fock,energy=context.scf_state_fock(density)
    seed_dense_density(calculator,state.coordinates_bohr,density,
        overlap=state.overlap,fock_hartree=np.array(fock,copy=True))
    return DensityGuessResult(density,float(energy),True,cycles)


@dataclass(frozen=True)
class SpinSCFResult:
    density: np.ndarray
    coefficients: np.ndarray
    occupations: np.ndarray
    orbital_energies_hartree: np.ndarray
    energy_hartree: float
    internal_energy_hartree: float
    converged: bool
    iterations: int
    density_residual: float
    orbital_residual: float
    spin_energy_hartree: float = 0.


def newton_spin_scf(overlap, initial_spin_density, spin_electrons,
        fock_and_energy, *, temperature_kelvin=300., maximum_cycles=200,
        density_tolerance=1e-7, orbital_tolerance=1e-7,
        energy_tolerance=1e-9, fock_response=None, progress=None):
    """Relax separate spin orbitals for an unchanged supplied energy functional.

    The callback returns internal energy and two Focks. Fermi occupations and
    the existing entropy owner enforce the requested spin populations and
    electronic temperature. Damped matrix-free Newton steps solve the density
    fixed point; density, commutator and free-energy criteria certify the result.
    """
    from scipy.sparse.linalg import LinearOperator, gmres
    from .scc import BOLTZMANN_HARTREE_PER_KELVIN,electronic_entropy_energy
    s=np.asarray(overlap,dtype=float);density=np.asarray(initial_spin_density,dtype=float)
    counts=tuple(spin_electrons);n=len(s);temperature=float(temperature_kelvin)
    if (s.shape!=(n,n) or density.shape!=(2,n,n) or len(counts)!=2
            or any(int(v)!=v or v<0 or v>n for v in counts)
            or not np.isfinite(s).all() or not np.isfinite(density).all()
            or not np.allclose(s,s.T,atol=1e-12,rtol=0)
            or not np.allclose(density,density.transpose(0,2,1),atol=1e-10,rtol=0)
            or not np.isfinite(temperature) or temperature<0 or maximum_cycles<1
            or min(density_tolerance,orbital_tolerance,energy_tolerance)<=0):
        raise ValueError('Invalid spin SCF input or convergence controls')
    if max(abs(np.einsum('sij,ij->s',density,s)-counts))>1e-6:
        raise ValueError('Spin-density traces do not match the requested populations')
    chol=np.linalg.cholesky(s);orth=np.linalg.solve(chol.T,np.eye(n))
    left,right=np.triu_indices(n);factors=np.where(left!=right,np.sqrt(2.),1.)
    size=len(left);thermal=temperature*BOLTZMANN_HARTREE_PER_KELVIN
    def pack(a):return (a[:,left,right]*factors).ravel()
    def unpack(v):
        a=np.zeros((2,n,n));a[:,left,right]=np.asarray(v).reshape(2,size)/factors
        a[:,right,left]=a[:,left,right];return a
    def ao(p):return np.array([orth@v@orth.T for v in p])
    def step(p):
        da=ao(p);f,e=fock_and_energy(da);f=np.array(f,copy=True,dtype=float)
        if f.shape!=(2,n,n) or not np.isfinite(f).all() or not np.isfinite(e):
            raise ValueError('Spin functional returned invalid energy or Fock matrices')
        if not np.allclose(f,f.transpose(0,2,1),rtol=0,atol=1e-10):
            raise ValueError('Spin Fock matrices must be symmetric')
        eps=[];c=[];occ=[];mapped=[]
        for channel in range(2):
            energies,coeff=eigh(orth.T@f[channel]@orth,check_finite=False)
            o,_=spin_fermi_occupations(energies,2*int(counts[channel]),
                multiplicity=1,temperature_kelvin=temperature)
            eps.append(energies);c.append(coeff);occ.append(o);mapped.append((coeff*o)@coeff.T)
        free=float(e)+electronic_entropy_energy(occ[0],occ[1],temperature)
        return np.array(mapped)-p,float(e),free,f,np.array(eps),np.array(c),np.array(occ)
    p=np.array([chol.T@v@chol for v in density]);old_free=None
    for cycle in range(1,maximum_cycles+1):
        res,internal,free,f,eps,c,occ=step(p);da=ao(p)
        actual=float(np.max(abs(ao(res))))
        orbital=max(float(np.max(abs(fs@d@s-s@d@fs))) for fs,d in zip(f,da))
        change=np.inf if old_free is None else abs(free-old_free)
        if progress is not None:progress(cycle,actual,orbital,free,change)
        if actual<density_tolerance and orbital<orbital_tolerance and change<energy_tolerance:
            coeff=np.array([orth@v for v in c]);returned=np.array([(v*o)@v.T for v,o in zip(coeff,occ)])
            final_f,final_e=fock_and_energy(returned);final_f=np.asarray(final_f)
            final_orbital=max(float(np.max(abs(fs@d@s-s@d@fs))) for fs,d in zip(final_f,returned))
            final_free=float(final_e)+electronic_entropy_energy(occ[0],occ[1],temperature)
            final_residual=float(np.max(abs(ao(step(p+res)[0]))))
            if (final_residual<density_tolerance and final_orbital<orbital_tolerance
                    and abs(final_free-free)<energy_tolerance):
                return SpinSCFResult(returned,coeff,occ,eps,final_free,float(final_e),True,cycle,final_residual,final_orbital)
        old_free=free
        if actual<density_tolerance:
            p=p+res;continue
        response=[];diagonal=[]
        for energies,o in zip(eps,occ):
            de=energies[:,None]-energies[None,:];df=o[:,None]-o[None,:]
            m=np.divide(df,de,out=np.zeros_like(df),where=abs(de)>1e-10)
            deriv=o*(1-o)/thermal if thermal>0 else np.zeros(n)
            same=abs(de)<=1e-10;m[same]=(-.5*(deriv[:,None]+deriv[None,:]))[same]
            np.fill_diagonal(m,0.);response.append(m);diagonal.append(deriv)
        co=np.array([orth@v for v in c])
        def action(vec):
            direction=unpack(vec);dp=ao(direction)
            if fock_response is None:
                h=1e-5/max(np.linalg.norm(dp),1e-8)
                plus=np.array(fock_and_energy(da+h*dp)[0],copy=True)
                minus=np.array(fock_and_energy(da-h*dp)[0],copy=True)
                dfock=(plus-minus)/(2*h)
            else:dfock=fock_response(da,dp)
            mapped=[]
            for k in range(2):
                mo=co[k].T@dfock[k]@co[k];dr=response[k]*mo;deriv=diagonal[k]
                diag=np.zeros(n) if deriv.sum()<1e-15 else deriv*(np.dot(deriv,np.diag(mo))/deriv.sum()-np.diag(mo))
                np.fill_diagonal(dr,diag);mapped.append(c[k]@dr@c[k].T)
            return pack(np.array(mapped)-direction)
        operator=LinearOperator((2*size,2*size),matvec=action,dtype=float)
        delta,info=gmres(operator,-pack(res),rtol=.005,atol=1e-12,restart=40,maxiter=4)
        direction=unpack(delta);control=float(np.linalg.norm(res))
        for damping in range(13):
            candidate=p+2.**(-damping)*direction
            try:trial=np.linalg.norm(step(candidate)[0])
            except (ValueError,FloatingPointError):continue
            if trial<control:p=candidate;break
        else:raise RuntimeError(f'Spin SCF Newton line search stalled; density residual {actual:g}, GMRES {info}')
    raise RuntimeError(f'Spin SCF did not meet unchanged convergence criteria after {maximum_cycles} cycles')
