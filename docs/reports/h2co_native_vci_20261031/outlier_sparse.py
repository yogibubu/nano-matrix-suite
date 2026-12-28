"""Sparse counterpart of the retained LOCK Hamiltonian, in cm-1."""
from collections import defaultdict
import numpy as np
from scipy.sparse import block_diag,coo_matrix,csr_matrix,kron
from matrix_rovib.native_rotor import angular_momentum_operators,rotational_hamiltonian

def sparse_hamiltonian(model,J):
 n=len(model.states);r=2*J+1;angular=angular_momentum_operators(J,model.states[0].rotor.representation)
 H=block_diag([csr_matrix((rotational_hamiltonian(s.rotor,J)+np.eye(r)*s.energy_MHz)/29979.2458) for s in model.states],format='csr')
 groups=defaultdict(list)
 for c in model.couplings:groups[c.rotation_word].append(c)
 for word,cs in groups.items():
  op=np.eye(r,dtype=complex)
  for axis in word:op=op@angular[axis]
  entries=[complex(c.value_MHz,c.imaginary_MHz)/29979.2458*(.5 if c.left==c.right else 1) for c in cs]
  vib=coo_matrix((entries,([c.left for c in cs],[c.right for c in cs])),shape=(n,n)).tocsr()
  piece=kron(vib,csr_matrix(op),format='csr');H+=piece+piece.conj().T
 return H

