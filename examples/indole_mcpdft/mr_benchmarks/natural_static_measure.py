"""Published NO-occupation dynamic/nondynamic indices (C6CP03072F).

Spin-natural occupations are in [0,1]. IND=.5 sum n(1-n),
IT=.25 sum sqrt(n(1-n)), ID=IT-IND. Primary descriptor q=IND/IT.
Idempotent collinear high-spin and closed-shell references both give zero.
"""
import numpy as np


def indices(dm1s,core=0):
    occupations=[]
    expected=[]
    for matrix in dm1s:
        matrix=np.asarray(matrix)
        np.testing.assert_allclose(matrix,matrix.conj().T,rtol=0,atol=1e-10)
        vals=np.linalg.eigvalsh(matrix)
        assert vals.min()>=-1e-8 and vals.max()<=1+1e-8,('Nonrepresentable 1-RDM spectrum',vals.min(),vals.max())
        vals=np.clip(vals,0,1)
        occupations.append(np.r_[np.ones(core),vals][::-1].tolist())
        expected.append(float(np.trace(matrix).real+core))
    occ=np.concatenate(occupations);w=occ*(1-occ)
    ind=.5*float(np.sum(w));it=.25*float(np.sum(np.sqrt(w)));dynamic=it-ind
    assert dynamic>=-1e-12
    q=ind/it if it>1e-14 else 0.
    assert -1e-12<=q<=1+1e-12
    n=sum(expected)
    return dict(spin_natural_occupations=occupations,spin_electron_counts=expected,I_ND=ind,I_D=max(0.,dynamic),I_T=it,
                static_fraction=q,normalized_I_ND=2*ind/n,
                spin_convention='Collinear spin-natural spectra of the retained M_S state; not a spin-multiplet average.')


def fixtures():
    closed=indices([np.diag([1.,0.]),np.diag([1.,0.])]);assert closed['I_ND']==closed['static_fraction']==0.
    high=indices([np.diag([1.,1.,1.]),np.diag([1.,0.,0.])]);assert high['I_ND']==high['static_fraction']==0.
    maximum=indices([np.eye(2)/2,np.eye(2)/2]);np.testing.assert_allclose([maximum['I_ND'],maximum['I_D'],maximum['static_fraction']],[.5,0,1],rtol=0,atol=1e-14)
    dm=[np.diag([.97,.03]),np.diag([.8,.2])];baseline=indices(dm)
    r=np.array([[.6,-.8],[.8,.6]])
    transformed=indices([r@d@r.T for d in dm])
    np.testing.assert_allclose([transformed[k] for k in ['I_ND','I_D','static_fraction']],[baseline[k] for k in ['I_ND','I_D','static_fraction']],rtol=0,atol=1e-13)
    np.testing.assert_allclose(indices(dm[::-1])['static_fraction'],baseline['static_fraction'],rtol=0,atol=1e-14)
    return dict(status='PASS',checks=['Closed-shell determinant zero','High-spin determinant zero','Two-orbital strongly correlated singlet limit','Orbital-unitary invariance','Spin interchange'])
