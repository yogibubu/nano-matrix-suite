"""Energy-and-gradient distillation of local capture surfaces.

Training optionally uses PyTorch; exported inference uses NumPy only. A network
models the conservative residual. It does not replace the high-level radial
reference, and surrogate-generated labels remain distinct from QM evidence.
"""
from dataclasses import dataclass
import hashlib,json
import numpy as np


@dataclass
class EnergyGradientNetwork:
    layers: tuple
    center: np.ndarray
    scale: np.ndarray
    energy_scale: float
    provenance: dict

    def _value_gradient(self,x):
        x=np.asarray(x,float);h=(x-self.center)/self.scale
        jac=np.broadcast_to(np.diag(1/self.scale),(len(x),len(self.scale),len(self.scale))).copy()
        for i,(weight,bias) in enumerate(self.layers):
            h=h@weight.T+bias
            jac=np.einsum('oi,nid->nod',weight,jac)
            if i<len(self.layers)-1:
                h=np.tanh(h);jac*=1-h[:,:,None]**2
        return h[:,0]*self.energy_scale,jac[:,0]*self.energy_scale

    def predict(self,points,directions=None,*,anchors=None,anchor_directions=None,
                amplitudes=None,amplitude_derivatives=None):
        x=np.asarray(points,float)
        dx=np.broadcast_to(np.eye(x.shape[1]),(len(x),x.shape[1],x.shape[1])) if directions is None else np.asarray(directions,float)
        value,gradient=self._value_gradient(x)
        derivative=np.einsum('nd,nkd->nk',gradient,dx)
        if anchors is not None:
            ref,refgrad=self._value_gradient(np.asarray(anchors,float))
            dr=np.asarray(anchor_directions,float)
            if dr.shape!=dx.shape:raise ValueError('transported reference derivatives required')
            value-=ref;derivative-=np.einsum('nd,nkd->nk',refgrad,dr)
        if amplitudes is not None:
            amp=np.asarray(amplitudes,float);damp=np.asarray(amplitude_derivatives,float)
            if amp.shape!=value.shape or damp.shape!=derivative.shape:
                raise ValueError('envelope and its physical derivatives required')
            derivative=amp[:,None]*derivative+damp*value[:,None]
            value=amp*value
        return value,derivative

    @classmethod
    def fit(cls,points,energies,derivatives,directions,*,source_kinds,source_ids,
            anchors=None,anchor_directions=None,amplitudes=None,amplitude_derivatives=None,
            weights=None,hidden=(32,32),energy_scale=.005,energy_tolerance=1e-4,
            gradient_tolerance=1e-4,epochs=500,seed=0,learning_rate=.003):
        import torch
        x=np.asarray(points,float);e=np.asarray(energies,float);g=np.asarray(derivatives,float);dx=np.asarray(directions,float)
        if (x.ndim!=2 or len(x)<2 or dx.ndim!=3 or dx.shape[0]!=len(x) or dx.shape[2]!=x.shape[1]
                or e.shape!=(len(x),) or g.shape!=dx.shape[:2]
                or len(source_kinds)!=len(x) or len(source_ids)!=len(x)
                or not set(source_kinds)<= {'qm_training','local_teacher','qm_boundary_training'}
                or not all(source_ids) or energy_tolerance<=0 or gradient_tolerance<=0):
            raise ValueError('energy/gradient training with explicit non-validation label provenance required')
        if not any(k.startswith('qm_') for k in source_kinds):
            raise ValueError('teacher-only data cannot establish a QM-trained model')
        if not all(np.all(np.isfinite(v)) for v in (x,e,g,dx)):
            raise ValueError('finite training observations required')
        center=x.mean(0);scale=np.maximum(x.std(0),.1)
        torch.manual_seed(seed)
        dimensions=(x.shape[1],*hidden,1);modules=[]
        for i,(left,right) in enumerate(zip(dimensions[:-1],dimensions[1:])):
            modules.append(torch.nn.Linear(left,right,dtype=torch.float64))
            if i<len(dimensions)-2:modules.append(torch.nn.Tanh())
        network=torch.nn.Sequential(*modules)
        tensor=lambda value:torch.as_tensor(np.asarray(value),dtype=torch.float64)
        tx=tensor(x).requires_grad_(True);td=tensor(dx);te=tensor(e);tg=tensor(g)
        tc,ts=tensor(center),tensor(scale)
        tr=None if anchors is None else tensor(anchors).requires_grad_(True)
        tdr=None if tr is None else tensor(anchor_directions)
        amp=torch.ones(len(x),dtype=torch.float64) if amplitudes is None else tensor(amplitudes)
        da=torch.zeros_like(tg) if amplitudes is None else tensor(amplitude_derivatives)
        w=torch.ones(len(x),dtype=torch.float64) if weights is None else tensor(weights)
        if torch.any(w<0) or not torch.isfinite(w).all() or w.sum()<=0:raise ValueError('positive finite training weights required')
        w=w/w.sum()
        optimizer=torch.optim.Adam(network.parameters(),lr=learning_rate)
        history=[]
        for epoch in range(epochs):
            optimizer.zero_grad()
            tx.grad=None
            if tr is not None:tr.grad=None
            raw=network((tx-tc)/ts)[:,0]*energy_scale
            grad=torch.autograd.grad(raw.sum(),tx,create_graph=True)[0]
            derivative=torch.einsum('nd,nkd->nk',grad,td)
            if tr is not None:
                ref=network((tr-tc)/ts)[:,0]*energy_scale
                rg=torch.autograd.grad(ref.sum(),tr,create_graph=True)[0]
                raw=raw-ref;derivative=derivative-torch.einsum('nd,nkd->nk',rg,tdr)
            predicted_gradient=amp[:,None]*derivative+da*raw[:,None]
            predicted_energy=amp*raw
            loss=(w*((predicted_energy-te)/energy_tolerance)**2).sum()
            loss+=(w[:,None]*((predicted_gradient-tg)/gradient_tolerance)**2).sum()/max(1,g.shape[1])
            loss.backward();optimizer.step()
            if epoch%50==0 or epoch==epochs-1:history.append(dict(epoch=epoch,loss=float(loss.detach())))
        layers=tuple((m.weight.detach().numpy().copy(),m.bias.detach().numpy().copy()) for m in network if isinstance(m,torch.nn.Linear))
        provenance=dict(torch_version=torch.__version__,seed=seed,epochs=epochs,history=history,
            qm_configuration_count=sum(k.startswith('qm_') for k in source_kinds),
            surrogate_label_count=sum(k=='local_teacher' for k in source_kinds),
            source_kinds=list(source_kinds),source_ids=list(source_ids),validation_used_for_training=False,
            energy_and_gradient_loss=True,independent_QM_validation_required=True)
        model=cls(layers,center,scale,energy_scale,provenance)
        pe,pg=model.predict(x,dx,anchors=anchors,anchor_directions=anchor_directions,amplitudes=amplitudes,amplitude_derivatives=amplitude_derivatives)
        provenance.update(training_energy_max=float(np.max(abs(pe-e))),training_gradient_max=float(np.max(abs(pg-g))),training_gate_pass=bool(np.max(abs(pe-e))<=energy_tolerance and np.max(abs(pg-g))<=gradient_tolerance))
        return model

    def refine_lbfgs(self,points,energies,derivatives,directions,*,amplitudes=None,
                     amplitude_derivatives=None,energy_tolerance=1e-4,gradient_tolerance=1e-4,
                     max_iter=500,checkpoint=None):
        """Continue fixed network weights with the same native E/G objective."""
        import torch
        x,e,g,dx=(np.asarray(v,float) for v in (points,energies,derivatives,directions))
        if (x.ndim!=2 or len(x)<2 or dx.ndim!=3 or dx.shape[0]!=len(x) or dx.shape[2]!=x.shape[1]
                or e.shape!=(len(x),) or g.shape!=dx.shape[:2] or max_iter<1
                or min(energy_tolerance,gradient_tolerance)<=0
                or not all(np.isfinite(v).all() for v in (x,e,g,dx))):
            raise ValueError('finite compatible E/G refinement data required')
        kinds=self.provenance.get('source_kinds',[])
        if (len(kinds)!=len(x) or not set(kinds)<={'qm_training','local_teacher','qm_boundary_training'}
                or not any(k.startswith('qm_') for k in kinds)
                or len(self.provenance.get('source_ids',[]))!=len(x)):
            raise ValueError('refinement requires the original training-label provenance')
        modules=[]
        for i,(weight,bias) in enumerate(self.layers):
            layer=torch.nn.Linear(weight.shape[1],weight.shape[0],dtype=torch.float64)
            with torch.no_grad():
                layer.weight.copy_(torch.as_tensor(weight));layer.bias.copy_(torch.as_tensor(bias))
            modules.append(layer)
            if i<len(self.layers)-1:modules.append(torch.nn.Tanh())
        network=torch.nn.Sequential(*modules)
        tensor=lambda value:torch.as_tensor(np.asarray(value),dtype=torch.float64)
        tx=tensor(x).requires_grad_(True);td,te,tg=tensor(dx),tensor(e),tensor(g)
        tc,ts=tensor(self.center),tensor(self.scale)
        amp=(torch.ones(len(x),dtype=torch.float64) if amplitudes is None else tensor(amplitudes))
        damp=torch.zeros_like(tg) if amplitudes is None else tensor(amplitude_derivatives)
        if amp.shape!=te.shape or damp.shape!=tg.shape or not torch.isfinite(amp).all() or not torch.isfinite(damp).all():
            raise ValueError('finite compatible physical envelope derivatives required')
        optimizer=torch.optim.LBFGS(network.parameters(),max_iter=int(max_iter),line_search_fn='strong_wolfe')
        evaluations=0;best=float('inf');history=[]
        def exported(provenance):
            layers=tuple((m.weight.detach().numpy().copy(),m.bias.detach().numpy().copy())
                         for m in network if isinstance(m,torch.nn.Linear))
            return type(self)(layers,self.center.copy(),self.scale.copy(),self.energy_scale,provenance)
        def closure():
            nonlocal evaluations,best
            optimizer.zero_grad();tx.grad=None
            raw=network((tx-tc)/ts)[:,0]*self.energy_scale
            grad=torch.autograd.grad(raw.sum(),tx,create_graph=True)[0]
            predicted_g=amp[:,None]*torch.einsum('nd,nkd->nk',grad,td)+damp*raw[:,None]
            loss=(((amp*raw-te)/energy_tolerance)**2).mean()
            loss+=(((predicted_g-tg)/gradient_tolerance)**2).sum()/len(x)/max(1,g.shape[1])
            loss.backward();evaluations+=1;value=float(loss.detach())
            if not np.isfinite(value):raise FloatingPointError('nonfinite native NN refinement loss')
            if value<best:
                best=value;info=dict(objective=value,closure_evaluations=evaluations)
                if checkpoint is not None:
                    partial={k:v for k,v in self.provenance.items() if k not in ('training_energy_max','training_gradient_max','training_gate_pass')}
                    partial['refinement_checkpoint']=info
                    checkpoint(exported(partial),info)
            if evaluations%25==0 or evaluations==1:history.append(dict(evaluation=evaluations,loss=value))
            return loss
        optimizer.step(closure)
        state=optimizer.state[next(iter(network.parameters()))]
        provenance=dict(self.provenance)
        provenance['lbfgs']=dict(optimizer='torch.optim.LBFGS',max_iter=int(max_iter),
            iterations=int(state.get('n_iter',0)),function_evaluations=int(state.get('func_evals',0)),
            max_eval=optimizer.param_groups[0]['max_eval'],history_size=100,line_search='strong_wolfe',
            tolerance_grad=1e-7,tolerance_change=1e-9,history=history,
            initial_network_id=self.potential_id,center_scale_and_architecture_frozen=True)
        model=exported(provenance)
        pe,pg=model.predict(x,dx,amplitudes=amplitudes,amplitude_derivatives=amplitude_derivatives)
        provenance.update(training_energy_max=float(abs(pe-e).max()),training_gradient_max=float(abs(pg-g).max()),
            training_gate_pass=bool(abs(pe-e).max()<=energy_tolerance and abs(pg-g).max()<=gradient_tolerance))
        return model

    def to_dict(self):
        return dict(schema='matrix.bane.energy_gradient_network.v1',layers=[dict(weight=w.tolist(),bias=b.tolist()) for w,b in self.layers],
            center=self.center.tolist(),scale=self.scale.tolist(),energy_scale=self.energy_scale,provenance=self.provenance)

    @classmethod
    def from_dict(cls,value):
        if value.get('schema')!='matrix.bane.energy_gradient_network.v1':raise ValueError('unsupported neural capture surface')
        return cls(tuple((np.asarray(v['weight']),np.asarray(v['bias'])) for v in value['layers']),np.asarray(value['center']),np.asarray(value['scale']),float(value['energy_scale']),value['provenance'])

    @property
    def potential_id(self):
        return hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True).encode()).hexdigest()


@dataclass
class SymmetricEnvelopedNetwork:
    """Native E/G network with exact symmetry and the native radial envelope."""
    network: EnergyGradientNetwork
    input_scale: np.ndarray
    symmetry_permutations: tuple
    envelope_normalization: float
    envelope_scale_angstrom: float = 3.
    envelope_power: int = 4
    envelope_feature_power: int = -4
    envelope_indices: tuple = (0,)

    def __post_init__(self):
        from .capture_pes import EnvelopedHermiteResidual
        self.input_scale=np.asarray(self.input_scale,float)
        d=len(self.network.center)
        if (self.input_scale.shape!=(d,) or not np.isfinite(self.input_scale).all()
                or np.any(self.input_scale<=0)):
            raise ValueError('finite positive network input units required')
        self.symmetry_permutations=tuple(tuple(p) for p in self.symmetry_permutations)
        for p in self.symmetry_permutations:
            if not np.array_equal(self.input_scale,self.input_scale[list(p)]):
                raise ValueError('input units must preserve molecular symmetry')
        dummy=np.ones((1,d))
        self._envelope=EnvelopedHermiteResidual(dummy,np.empty((1,0,d)),np.zeros(1),np.ones(d),0.,
            self.envelope_normalization,envelope_scale_angstrom=self.envelope_scale_angstrom,
            envelope_power=self.envelope_power,reflection=(1.,)*d,envelope_indices=tuple(self.envelope_indices),
            envelope_feature_power=self.envelope_feature_power,symmetry_permutations=self.symmetry_permutations)
        if not self.symmetry_permutations:raise ValueError('explicit molecular permutation group required')

    def predict(self,points,directions=None):
        x=np.asarray(points,float);d=x.shape[1]
        dx=(np.broadcast_to(np.eye(d),(len(x),d,d)) if directions is None else np.asarray(directions,float))
        operator=self._envelope.envelope_operator(x,dx)
        amp,damp=operator[:,0,0],operator[:,1:,0]
        value=np.zeros(len(x));derivative=np.zeros(dx.shape[:2])
        for p in self.symmetry_permutations:
            e,g=self.network.predict(x[:,p]/self.input_scale,dx[:,:,p]/self.input_scale,
                amplitudes=amp,amplitude_derivatives=damp)
            value+=e;derivative+=g
        count=len(self.symmetry_permutations)
        return value/count,derivative/count

    def energy_values(self,points):
        x=np.asarray(points,float)
        return self.predict(x,np.empty((len(x),0,x.shape[1])))[0]

    def to_dict(self):
        record=dict(schema='matrix.bane.symmetric_nn_residual.v1',network=self.network.to_dict(),
            input_scale=self.input_scale.tolist(),symmetry_permutations=[list(p) for p in self.symmetry_permutations],
            envelope_normalization=self.envelope_normalization,envelope_scale_angstrom=self.envelope_scale_angstrom,
            envelope_power=self.envelope_power,envelope_feature_power=self.envelope_feature_power)
        if tuple(self.envelope_indices)!=(0,):
            record.update(schema='matrix.bane.symmetric_nn_residual.v2',envelope_indices=list(self.envelope_indices))
        return record

    @classmethod
    def from_dict(cls,record):
        if record.get('schema') not in ('matrix.bane.symmetric_nn_residual.v1','matrix.bane.symmetric_nn_residual.v2'):raise ValueError('unsupported neural residual')
        indices=tuple(record['envelope_indices']) if record['schema'].endswith('.v2') else (0,)
        return cls(EnergyGradientNetwork.from_dict(record['network']),np.asarray(record['input_scale']),
            tuple(tuple(p) for p in record['symmetry_permutations']),record['envelope_normalization'],
            record['envelope_scale_angstrom'],record['envelope_power'],record['envelope_feature_power'],indices)
