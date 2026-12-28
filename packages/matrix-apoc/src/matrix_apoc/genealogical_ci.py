"""Exact singlet genealogical spin coupling in alpha-then-beta determinants.

Characters 0/1 denote empty/doubly occupied orbitals; a/b increase/decrease
the intermediate spin by one half. Condon--Shortley spin phases and the
fermionic spatial-to-spin ordering are explicit. Native-code phases must be
qualified against exported coefficients before using this representation.
"""
from functools import lru_cache
import math
import numpy as np


@lru_cache(maxsize=8192)
def singlet_csf_expansion(configuration):
    if not configuration or set(configuration)-set('01ab'):
        raise ValueError('explicit 0/1/a/b genealogical configuration required')
    spin=0
    for symbol in configuration:
        spin += (symbol=='a')-(symbol=='b')
        if spin<0:raise ValueError('negative intermediate spin in genealogical configuration')
    if spin:raise ValueError('singlet final spin required')
    closed=sum(1<<i for i,c in enumerate(configuration) if c=='1')
    branches={(closed,closed,0):1.};j=0
    for orbital,symbol in enumerate(configuration):
        if symbol not in 'ab':continue
        next_branches={}
        for (alpha,beta,m),coefficient in branches.items():
            for sigma in (1,-1):
                numerator=(j+sigma*m+2) if symbol=='a' else (j-sigma*m)
                if numerator<=0:continue
                weight=math.sqrt(numerator/(2*(j+1)))
                if symbol=='b' and sigma==1:weight=-weight
                key=(alpha|(1<<orbital) if sigma==1 else alpha,
                     beta|(1<<orbital) if sigma==-1 else beta,m+sigma)
                next_branches[key]=coefficient*weight
        branches=next_branches;j+=1 if symbol=='a' else -1
    result=[]
    for (alpha,beta,m),coefficient in branches.items():
        if m:continue
        electrons=alpha.bit_count()
        crossings=sum((beta&((1<<i)-1)).bit_count() for i in range(len(configuration)) if alpha&(1<<i))
        sign=(-1)**(crossings+electrons*(electrons-1)//2)
        result.append((alpha,beta,sign*coefficient))
    if not np.isclose(sum(c*c for _,_,c in result),1.,atol=1e-12,rtol=0):
        raise ValueError('genealogical singlet expansion is not normalized')
    return tuple(result)


def project_ci_onto_singlet_csfs(ci,strings,configurations):
    ci=np.asarray(ci,float);strings=np.asarray(strings,int)
    if ci.shape!=(len(strings),len(strings)) or not np.isfinite(ci).all():
        raise ValueError('complete finite alpha/beta CI coefficient matrix required')
    position={int(s):i for i,s in enumerate(strings)}
    if len(position)!=len(strings):raise ValueError('distinct determinant strings required')
    return np.array([sum(c*ci[position[a],position[b]] for a,b,c in singlet_csf_expansion(config))
                     for config in configurations])


def gaussian_guga_singlet_phases(configurations):
    """Creation-order phase of the Gaussian singlet GUGA step vectors.

    Raising steps are ordered among the open shells. Inserting a doubly
    occupied orbital past an open-shell creation string contributes its
    fermionic parity. This is a basis convention, not a molecular sign fit.
    Coefficient agreement with the actual native output remains mandatory.
    """
    signs=[]
    for configuration in configurations:
        singlet_csf_expansion(configuration)
        opened=0;exponent=0
        for symbol in configuration:
            if symbol=='a':exponent+=opened;opened+=1
            elif symbol=='b':opened+=1
            elif symbol=='1':exponent+=opened
        signs.append((-1.)**exponent)
    return np.array(signs)


def qualify_printed_guga_phase(projected_csfs,configurations,printed_indices,
                              printed_coefficients,*,rounding_bound=5e-8):
    """Recover a root phase only if every printed coefficient agrees.

    A printed subset qualifies the sign of a separately normalized complete
    CI vector. It never replaces that vector or renormalizes the printed tail.
    """
    full=np.asarray(projected_csfs,float)*gaussian_guga_singlet_phases(configurations)
    indices=np.asarray(printed_indices,int);native=np.asarray(printed_coefficients,float)
    if (full.shape!=(len(configurations),) or indices.shape!=native.shape or len(indices)<2
            or min(indices)<0 or max(indices)>=len(full) or len(set(indices))!=len(indices)
            or not np.isfinite(native).all() or abs(full@full-1)>1e-8):
        raise ValueError('normalized complete CSF projection and distinct native coefficients required')
    values=full[indices];phase=float(np.sign(values@native))
    residual=float(np.max(abs(native-phase*values)))
    # Native CI output rounds each coefficient to seven decimal places.
    if phase==0 or residual>rounding_bound+1e-8:
        raise ValueError('native GUGA phase does not match every printed CI coefficient')
    return dict(phase=phase,maximum_coefficient_error=residual,
        printed_coefficients=len(indices),printed_norm_squared=float(native@native),
        full_norm_squared=float(full@full),rounding_bound=rounding_bound,
        convention='Gaussian singlet GUGA raising-step and pair-insertion creation order')


def write_gaussian_full_diag_spin_map(source_log,output,*,electrons,orbitals):
    """Export exact CSF spin coupling; printed coefficient values are never used.

    Gaussian supplies the complete indexed CSF labels. The established singlet
    creation-order convention supplies the sparse determinant transformation.
    """
    from pathlib import Path
    import hashlib,re
    source=Path(source_log);text=source.read_text(errors='replace')
    matches=re.findall(r'Configuration\s+(\d+) Symmetry\s+\d+\s+([01ab]+)',text)
    basis={}
    for i,configuration in matches:
        index=int(i)
        if index in basis and basis[index]!=configuration:
            raise ValueError('ambiguous CSF tables from different native active spaces')
        basis[index]=configuration
    if not basis or set(basis)!=set(range(1,max(basis)+1)):
        raise ValueError('complete indexed Gaussian CSF labels required')
    configs=[basis[i] for i in sorted(basis)]
    if electrons%2 or any(len(c)!=orbitals or 2*c.count('1')+c.count('a')+c.count('b')!=electrons for c in configs):
        raise ValueError('native CSF labels differ from the declared singlet CAS')
    phases=gaussian_guga_singlet_phases(configs);entries=[];groups={}
    for i,(config,phase) in enumerate(zip(configs,phases),1):
        expansion={(a,b):phase*c for a,b,c in singlet_csf_expansion(config)}
        occupation=tuple(2 if s=='1' else 1 if s in 'ab' else 0 for s in config)
        for previous in groups.get(occupation,[]):
            if abs(sum(value*previous.get(key,0.) for key,value in expansion.items()))>1e-12:
                raise ValueError('native CSF spin map is not orthogonal')
        groups.setdefault(occupation,[]).append(expansion)
        entries.extend((i,a,b,value) for (a,b),value in expansion.items())
    result=f'{orbitals} {electrons//2} {len(configs)} {len(entries)}\n'
    result+=''.join(f'{i} {a} {b} {c:.17e}\n' for i,a,b,c in entries)
    target=Path(output)
    if target.exists() and target.read_text()!=result:raise ValueError('never replace a different native CSF map')
    target.write_text(result)
    return dict(source_log_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        spin_map_sha256=hashlib.sha256(result.encode()).hexdigest(),configurations=len(configs),
        determinant_couplings=len(entries),printed_coefficients_used=False)
