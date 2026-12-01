"""Original AYTY2015 symmetrized dipole surface, in a supplied Cartesian frame.

Parameters are read unchanged from the journal supplement. Bond lengths are
Angstrom, angles radians internally, output Debye. The vectors implement the
TROVE ZXY2_SYMADAP projection convention, not an identification of symmetry
components with fixed Cartesian axes away from a planar reference.
"""
from pathlib import Path
import hashlib
import numpy as np


class PublishedH2CODipole:
    def __init__(self, directory):
        self.directory = Path(directory)
        path = self.directory/'H2CO_DMS_2014.params'
        lines = path.read_text().splitlines()
        counts = tuple(map(int,lines[0].split()))
        self.components = []; cursor = 1
        for count in counts:
            rows = [line.split() for line in lines[cursor:cursor+count]]
            cursor += count
            powers = np.array([[int(x) for x in row[1:7]] for row in rows],int)
            coefficients = np.array([float(row[7]) for row in rows])
            self.components.append((coefficients[:3],powers[3:],coefficients[3:]))
        if cursor != len(lines) or counts != (158,72,113):
            raise ValueError('unexpected published AYTY2015 parameter layout')
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    def symmetrized(self, coordinates):
        """Input order CO, CH1, CH2 (Angstrom), H1CO,H2CO,rho (radians)."""
        s = np.atleast_2d(np.asarray(coordinates,float))
        result = np.empty((len(s),3))
        for axis,(reference,powers,coef) in enumerate(self.components):
            y = s.copy()
            y[:,:3] -= reference[[0,1,1]]
            y[:,3:5] -= np.deg2rad(reference[2])
            y[:,5] = 1+np.cos(s[:,5])
            tables = [np.power(y[:,i,None],np.arange(powers[:,i].max()+1)[None,:]) for i in range(6)]
            terms = np.ones((len(s),len(coef)))
            for i in range(6): terms *= tables[i][:,powers[:,i]]
            result[:,axis] = terms@coef
        result[:,1] *= np.sin(s[:,5])
        return result

    def cartesian(self, xyz_angstrom):
        x = np.asarray(xyz_angstrom,float)
        scalar = x.ndim == 2
        if scalar: x=x[None]
        x = x-x[:,0,None,:]
        co,ch1,ch2 = x[:,1],x[:,2],x[:,3]
        norm = lambda v: np.sqrt(np.sum(v*v,axis=-1))
        unit = lambda v: v/norm(v)[:,None]
        rc,r1,r2 = norm(co),norm(ch1),norm(ch2)
        a1 = np.arccos(np.clip(np.sum(ch1*co,axis=1)/(r1*rc),-1,1))
        a2 = np.arccos(np.clip(np.sum(ch2*co,axis=1)/(r2*rc),-1,1))
        n1,n2 = unit(np.cross(ch1,co)),unit(np.cross(co,ch2))
        a = unit(co); b1 = unit(n1+n2); b2 = unit(np.cross(a,b1))
        rho = np.pi+2*np.arctan2(np.sum(n1*b2,axis=1),np.sum(n1*b1,axis=1))
        dip = self.symmetrized(np.column_stack((rc,r1,r2,a1,a2,rho)))
        vectors = np.stack((a,b1,b2),axis=1)
        result = np.einsum('pa,pai->pi',dip,vectors)
        return result[0] if scalar else result
