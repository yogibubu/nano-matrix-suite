"""Benchmark maps for the supplied water X/B/D optical reference (not QM)."""
import numpy as np
from qualify_water_reference import WaterReference


class WaterOpticalReference(WaterReference):
    def jacobi(self,r,R,cosine,*,first_mass,center_mass):
        r,R,cosine=np.broadcast_arrays(r,R,cosine)
        ra=r*first_mass/(first_mass+center_mass)
        second=np.sqrt(R*R+ra*ra+2*R*ra*cosine)
        angle=np.clip((ra*ra+second*second-R*R)/(2*ra*second),-1.,1.)
        return r,second,angle

    def jacobi_field_and_moments(self,r,R,cosine,*,first_mass,center_mass):
        a,b,c=self.jacobi(r,R,cosine,first_mass=first_mass,center_mass=center_mass)
        field=self.matrix(a,b,c)
        _,vectors=np.linalg.eigh(field)
        cm=np.minimum(1.,abs(vectors[...,1,1]));sm=np.sqrt(1-cm*cm)
        dip=self.transition_moments(a,b,c)
        B=-dip[...,0,:];D=dip[...,1,:]
        mixed=np.stack((cm[...,None]*B+sm[...,None]*D,-sm[...,None]*B+cm[...,None]*D),axis=-2)
        ra=a*first_mass/(first_mass+center_mass)
        x=(b+ra)*np.sqrt((1-c)/2);z=(b-ra)*np.sqrt((1+c)/2)
        length=np.hypot(x,z);cr=z/length;sr=x/length
        moments=np.zeros(field.shape[:-1]+(2,))
        moments[...,1:3,0]=-mixed[...,1]*sr[...,None]+mixed[...,0]*cr[...,None]
        moments[...,1:3,1]= mixed[...,1]*cr[...,None]+mixed[...,0]*sr[...,None]
        return field,moments
