# Analytic complex singlet-TDA polarizability gradient

Use the existing PySCF singlet TDA action A, the electronic length dipoles
D[a,ia] = -<i|r_a|a>, and z = omega + i gamma (Hartree).
Solve the unchanged native full excitation space:

    (A + s z I) X_s,b = D_b, s = -1,+1
    alpha_ab = 2 sum_s D_a^T X_s,b

The factor 2 is the real closed-shell singlet convention used by the existing
TRINITY adapter. The product is bilinear, without complex conjugation.
For a nuclear Cartesian coordinate R, at fixed omega and gamma:

    alpha_ab,R = 2 sum_s [D_a,R^T X_s,b + D_b,R^T X_s,a
                          - X_s,a^T A_R X_s,b].

Nuclear displacements and derivatives of individual excitation roots are
unnecessary. The native CPHF nuclear response supplies occupied-MO derivatives.
The remaining MO connection is the symmetric orthonormal gauge:
U_oo = -S_R,oo/2, U_vv = -S_R,vv/2, U_ov = -U_vo^T - S_R,ov.
The AO position-integral derivatives and this connection give D_R.

For arbitrary real vectors v, PySCF's native TDA quadratic gradient gives
G(v)-G(0) = 2 v^T A_R v in this gauge. Off-shell use is qualified directly
against finite differences of the damped resolvent, rather than inferred from
an excited-state gradient test. Complex continuation uses
Q(a+ib)=Q(a)-Q(b)+i[Q(a+b)-Q(a)-Q(b)], and cross terms use polarization.
Native PySCF routines retain hybrid and range-separated exchange derivatives,
XC kernel derivatives, orbital relaxation, and basis/overlap derivatives.
The native numerical XC quadrature convention is retained. The API does not
silently include density fitting, solvent or additional response models.

Scope is restricted closed-shell B3LYP/CAM-B3LYP singlet TDA, not full TDDFT,
and first nuclear derivatives, not a fully analytic anharmonic property surface.
The reference is already SCF converged. The API never runs SCF, shifts roots,
changes the response model, or performs nuclear finite differences internally.
All qualifying molecular calculations run on Oracle. The separate finite
stencil is a numerical control at exactly the same conventional-integral model.

Reference: Barlini and Giovannini, arXiv:2612.38686v1 (2026), analytic damped
Raman formulation; PySCF tdrks.grad_elec, hessian.rhf.solve_mo1 and native TDA.
This implementation is independently assembled from PySCF native primitives;
it is not a port or redistribution of the unpublished eT source.
