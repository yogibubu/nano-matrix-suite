"""Exact degree and Hamiltonian-parity zeros before numerical contractions."""
import numpy as np


class ExactPropertySelection:
    def __init__(self,states,provider):
        from matrix_trinity.native_resonant_property import _DEGREES
        from matrix_trinity.reduced_resonant_transitions import _gf2_reduce
        if tuple(_DEGREES[[2,16,24]])!=(1,4,7):raise ValueError('Unqualified native property degrees')
        self.states=np.asarray(states,np.int64);self.labels=None
        if not hasattr(provider,'h_symmetry_basis'):return
        basis=provider.h_symmetry_basis;count=self.states.shape[1]
        pivots={int(v).bit_length()-1 for v in basis};free=[i for i in range(count) if i not in pivots]
        # Wide binary quotients retain the ordinary provider's exact path.
        if len(free)>63:return
        def compact(value):return sum(((value>>mode)&1)<<k for k,mode in enumerate(free))
        packed=np.packbits(self.states&1,axis=1,bitorder='little')
        self.labels=np.array([compact(_gf2_reduce(int.from_bytes(row.tobytes(),'little'),basis)) for row in packed],np.uint64)
        self.allowed=np.array(sorted(compact(v) for v in provider.allowed_property_cosets),np.uint64)

    def zeros(self,pairs):
        pairs=np.asarray(pairs,np.int64);a=self.states[pairs[:,0]];b=self.states[pairs[:,1]]
        distance=np.abs(a-b).sum(axis=1)
        zero=((distance%2==0)&(distance>4))|((distance%2==1)&(distance>7))
        if self.labels is not None:
            zero|=~np.isin(self.labels[pairs[:,0]]^self.labels[pairs[:,1]],self.allowed)
        return zero
