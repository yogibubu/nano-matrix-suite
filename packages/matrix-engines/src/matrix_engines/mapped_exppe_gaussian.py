"""Independent Exp-PE/Gaussian field on atom and rigid-frame virtual sites."""
from dataclasses import dataclass
import hashlib,json
import numpy as np
from .exppe_gaussian import ExpPEGaussianModel
from .virtual_sites import mapped_sites,mapped_site_jacobian


@dataclass
class MappedExpPEGaussianModel:
    atoms: tuple
    recipes: tuple
    model: ExpPEGaussianModel

    def __post_init__(self):
        self.atoms=tuple(self.atoms);self.recipes=tuple(json.loads(json.dumps(self.recipes)))
        if len(self.model.atoms)!=len(self.atoms)+len(self.recipes):
            raise ValueError('one backend site per atom and virtual-site recipe required')
        ids=self.model.fragment_ids
        for i,recipe in enumerate(self.recipes):
            members=[recipe[k] for k in ('origin','axis','plane') if k in recipe]
            if any(not isinstance(a,int) or not 0<=a<len(self.atoms) for a in members):
                raise ValueError('virtual-site frame must use original atom indices')
            if len(set(ids[members]))!=1 or ids[len(self.atoms)+i]!=ids[members[0]]:
                raise ValueError('a virtual-site frame must stay in one fragment')

    def evaluate_arrays(self,geometries_angstrom,*,gradient=True):
        x=np.asarray(geometries_angstrom,float)
        if x.ndim!=3 or x.shape[1:]!=(len(self.atoms),3) or not np.isfinite(x).all():
            raise ValueError('finite original-atom Cartesian batch required')
        if gradient:aug,jac=mapped_site_jacobian(x,self.recipes)
        else:aug=mapped_sites(x,self.recipes)
        e,g,q,details=self.model.evaluate_arrays(aug,gradient=gradient)
        if gradient:g=np.einsum('nva,nv->na',jac,g.reshape(len(x),-1)).reshape(x.shape)
        return e,g,q,details

    def __call__(self,geometries_angstrom):
        return self.evaluate_arrays(geometries_angstrom,gradient=False)[0]

    def cartesian_energy_gradient(self,xyz):
        e,g,_,_=self.evaluate_arrays(np.asarray(xyz)[None])
        return float(e[0]),g[0]

    def to_dict(self):
        return dict(schema='matrix.engines.mapped_exppe_gaussian.v1',atoms=list(self.atoms),
                    recipes=list(self.recipes),model=self.model.to_dict())

    @classmethod
    def from_dict(cls,record):
        if record.get('schema')!='matrix.engines.mapped_exppe_gaussian.v1':
            raise ValueError('unsupported mapped Gaussian field')
        return cls(tuple(record['atoms']),tuple(record['recipes']),ExpPEGaussianModel.from_dict(record['model']))

    @property
    def potential_id(self):
        return hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True,allow_nan=False).encode()).hexdigest()
