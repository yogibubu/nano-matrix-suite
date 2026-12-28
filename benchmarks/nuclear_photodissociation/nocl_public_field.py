"""Explicit public hybrid NOCl field; lengths bohr, angles through cos(theta)."""
import json
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants

class NOClPublicField:
    def __init__(self,path):
        self.data=json.loads(Path(path).read_text())
        self.cm=physical_constants['hartree-inverse meter relationship'][0]/100
        self.bohr_A=physical_constants['Bohr radius'][0]*1e10
        self.amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
        self.coefficients=np.zeros((4,5,7))
        for key,value in self.data['s1_coefficients'].items():self.coefficients[tuple(map(int,key[1:]))]=value

    def no_potential(self,r):
        p=self.data['no_emo'];r=np.asarray(r)*self.bohr_A;re=p['RE'];ref=re if p['RREF']<0 else p['RREF']
        power=np.where(r<re,p['PL'],p['PR']);y=(r**power-ref**power)/(r**power+ref**power)
        n=np.where(r<re,p['NL'],p['NR'])
        beta=sum(p.get('B'+str(i),0)*y**i*(n>=i) for i in range(9))
        return (p['VE']+(p['DE']-p['VE'])*(1-np.exp(-beta*(r-re)))**2)/self.cm

    def ground(self,R,r,cosine):
        value=np.zeros(np.broadcast_shapes(np.shape(R),np.shape(r),np.shape(cosine)))
        for term in self.data['s0_terms']:
            a,b,c=term['powers'];value+=term['coefficient']*R**a*r**b*cosine**c
        return value

    def interaction_operators(self,r,cosine):
        """Five exact angular/stretch factors multiplying eR*(1-eR)**m."""
        p=self.data['s1_maps'];br=np.asarray(r)-p['r_reference_bohr']
        bw=np.exp(p['cos_exponent']*np.asarray(cosine))-np.exp(p['cos_exponent']*np.cos(np.deg2rad(p['angle_reference_degrees'])))
        return np.array([sum(self.coefficients[i,m,k]*br**i*bw**k for i in range(4) for k in range(7)) for m in range(5)])
