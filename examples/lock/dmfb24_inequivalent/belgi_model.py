"""General LOCK product-DVR representation of the published BELGI operator set."""
from __future__ import annotations

import numpy as np

from matrix_rovib import (
    InternalRotorLAM,
    MultiLAMFourierTerm,
    MultiLAMP1RotationAnticommutatorTerm,
    MultiLAMP1RotationCubicTerm,
    MultiLAMP2RotationTerm,
    MultiLAMRotationTerm,
    MultiTopRAMParameters,
)

CM1_TO_MHZ = 29_979.2458


def published_parameters() -> MultiTopRAMParameters:
    """Return the 24DMFB constants expressed only through general operators."""
    # The symmetric metric is summed over both (1,2) and (2,1), so each
    # off-diagonal entry is one half of the published F12*p1*p2 coefficient.
    kinetic = np.asarray(
        [[161_617.3, -0.5 * 0.10538 * CM1_TO_MHZ],
         [-0.5 * 0.10538 * CM1_TO_MHZ, 162_487.8]],
        dtype=float,
    )
    # C[mu,a] multiplies p_mu J_a.  For (p-rho.J)^T F (p-rho.J),
    # rho[a,mu] = -1/2 (F^-1 C)[mu,a].  Axes are (Pz,Px,Py)=(a,b,c).
    linear = np.asarray([[-3_856.0, -1_759.1, 0.0], [6_131.4, -580.45, 0.0]])
    rho = -0.5 * np.linalg.solve(kinetic, linear)

    def rotation_term(matrix, harmonics, functions):
        return MultiLAMRotationTerm(tuple(tuple(float(x) for x in row) for row in matrix), harmonics, functions)

    zero = ("cos", "cos")
    rotation = []
    # The BELGI V3J/K/BC operators contain 1/2(1-cos 3 alpha).
    for axis, values in enumerate(((9.9, 248.0, 10.7), (-0.4611, -15.59, -0.3290))):
        iso, axial, bc = values
        matrix = 0.5 * iso * np.eye(3)
        matrix[0, 0] += 0.5 * axial
        matrix[1, 1] += 0.5 * bc
        matrix[2, 2] -= 0.5 * bc
        harmonic = (3, 0) if axis == 0 else (0, 3)
        functions = ("one_minus_cos", "cos") if axis == 0 else ("cos", "one_minus_cos")
        rotation.append(rotation_term(matrix, harmonic, functions))
    # The quadratic assembler sums both symmetric matrix entries.  BELGI's
    # V3,2AB multiplies 1/2 {Pz,Px}, so each entry carries half the coefficient.
    ab = np.zeros((3, 3)); ab[0, 1] = ab[1, 0] = 0.5 * 5.70
    rotation.append(rotation_term(ab, (0, 3), ("cos", "one_minus_cos")))
    ck = np.zeros((3, 3)); ck[0, 0] = -49.8
    rotation.append(rotation_term(ck, (3, 3), ("one_minus_cos", "one_minus_cos")))

    p2 = []
    for top, f_k, b_x in ((0, 7.63, 0.494), (1, 2.81, 0.0478)):
        matrix = np.zeros((3, 3)); matrix[0, 0] = f_k; matrix[1, 1] = b_x
        p2.append(MultiLAMP2RotationTerm(top, tuple(map(tuple, matrix)), (0, 0), zero))

    cubic = (
        MultiLAMP1RotationCubicTerm(0, (-0.00267, -0.00801, 0.0), (0, 0), zero),
    )
    anticommutators = (
        MultiLAMP1RotationAnticommutatorTerm(0, 0, 0, -0.208, (0, 0), zero),
        MultiLAMP1RotationAnticommutatorTerm(0, 0, 1, -0.1331, (0, 0), zero),
    )
    # BELGI reports the complete quadratic rotational tensor in its quasi-PAM
    # operator expansion.  MultiTopRAMParameters stores the bare tensor R and
    # LOCK adds rho F rho^T while expanding (p-rho.J)^T F (p-rho.J).  Complete
    # the square algebraically, including the induced off-diagonal element, so
    # that the assembled Hamiltonian recovers the published tensor exactly.
    quasi_rotation = np.diag([3_007.7, 1_282.88, 909.3679])
    bare_rotation = quasi_rotation - rho.T @ kinetic @ rho
    return MultiTopRAMParameters(
        A_MHz=float(bare_rotation[0, 0]),
        B_MHz=float(bare_rotation[1, 1]),
        C_MHz=float(bare_rotation[2, 2]),
        D_ab_MHz=float(bare_rotation[0, 1]),
        tops=(
            InternalRotorLAM("ortho-methyl", kinetic[0, 0], tuple(rho[0, :]), 233.92 * CM1_TO_MHZ),
            InternalRotorLAM("para-methyl", kinetic[1, 1], tuple(rho[1, :]), 16.860 * CM1_TO_MHZ),
        ),
        kinetic_couplings_MHz=((0.0, kinetic[0, 1]), (kinetic[1, 0], 0.0)),
        potential_couplings=(
            MultiLAMFourierTerm(
                -6.529 * CM1_TO_MHZ, (3, 3), ("one_minus_cos", "one_minus_cos")
            ),
        ),
        rotation_couplings=tuple(rotation),
        p2_rotation_couplings=tuple(p2),
        p1_rotation_cubic_couplings=cubic,
        p1_rotation_anticommutator_couplings=anticommutators,
        # Native Watson operators are P^4, P^2 Pz^2 and Pz^4; Table 4 prints
        # the constants beside their negated operators.
        quartic_distortion_MHz=(
            -0.0104595e-3, 0.21511e-3, 0.3614e-3, 0.0, 0.0
        ),
        distortion_reduction="A",
        nuclear_spin_weights=(1.0,) * 9,
    )


__all__ = ["published_parameters"]
