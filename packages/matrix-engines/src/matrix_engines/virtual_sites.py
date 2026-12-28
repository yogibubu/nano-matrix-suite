"""Rigid-frame charge-site geometry shared by independent interaction owners.

The axis/bisector/transverse maps are the existing MATRIX capture maps. Frame
components also represent plane-normal pivots of planar fragments exactly.
"""
import numpy as np


def _unit(v):
    return v/np.sqrt((v*v).sum(-1))[:,None]


def mapped_sites(x, recipes, *, unit=_unit, stack=np.stack, cross=np.cross):
    result=[x[:,i] for i in range(x.shape[1])]
    for recipe in recipes:
        kind=recipe['kind'];origin=x[:,recipe['origin']]
        u=unit(x[:,recipe['axis']]-origin)
        if kind=='axis':direction=recipe.get('sign',1.)*u
        elif kind=='bisector_normal':
            v=unit(x[:,recipe['plane']]-origin)
            direction=recipe['bisector']*unit(u+v)+recipe['normal']*unit(cross(u,v))
        elif kind in ('transverse_ring','frame'):
            v=x[:,recipe['plane']]-origin
            v=unit(v-u*(v*u).sum(-1)[:,None]);normal=cross(u,v)
            if kind=='frame':
                a,b,c=recipe['components'];direction=a*u+b*v+c*normal
            else:direction=np.cos(recipe['angle'])*v+np.sin(recipe['angle'])*normal
        else:raise ValueError('unsupported mapped site recipe')
        result.append(origin+recipe['distance_angstrom']*direction)
    return stack(result,axis=1)


def mapped_site_jacobian(geometries,recipes):
    """Differentiate the smooth geometry map, independently of any potential."""
    x=np.asarray(geometries,float);value=mapped_sites(x,recipes)
    jac=np.empty((len(x),value.shape[1]*3,x.shape[1]*3))
    for i in range(x.shape[1]*3):
        displaced=x.astype(complex);displaced.reshape(len(x),-1)[:,i]+=1.e-25j
        jac[:,:,i]=mapped_sites(displaced,recipes).imag.reshape(len(x),-1)/1.e-25
    return value,jac
