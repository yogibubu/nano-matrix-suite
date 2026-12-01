"""NumPy inference from the updated model export."""
import math

import numpy as np


def silu(x):
    return x/(1+np.exp(-np.clip(x, -80., 80.)))


def linear(x, weights, key):
    return x@weights[key+'.weight'].T+weights[key+'.bias']


def norm(x, weight=None, bias=None):
    centered = x-x.mean(-1, keepdims=True)
    result = centered/np.sqrt((centered*centered).mean(-1, keepdims=True)+np.float32(1e-5))
    return result if weight is None else result*weight+bias


def forward(features, weights):
    s = silu(linear(features['x'], weights, 'adapter.vertex.0'))
    e = silu(linear(np.concatenate((features['radial'], features['edge']), -1), weights, 'adapter.edge.0'))
    v = np.zeros((len(s), s.shape[1], 3), dtype=np.float32)
    send, receive, direction = features['senders'], features['receivers'], features['directions']
    for layer in range(4):
        base = f'core.{layer}.'
        node = linear(silu(linear(s, weights, base+'node.0')), weights, base+'node.2')
        filt = linear(silu(linear(e, weights, base+'filter.0')), weights, base+'filter.2')
        a, b, c = np.split(node[send]*filt, 3, -1)
        ds, dv = np.zeros_like(s), np.zeros_like(v)
        np.add.at(ds, receive, a)
        np.add.at(dv, receive, b[..., None]*v[send]+c[..., None]*direction[:, None, :])
        s, v = s+ds, v+dv
        u = np.einsum('nhc,hk->nkc', v, weights[base+'u.weight'])
        w = np.einsum('nhc,hk->nkc', v, weights[base+'v.weight'])
        magnitude = np.sqrt((w*w).sum(-1)+np.float32(1e-12))
        mix = linear(silu(linear(np.concatenate((s, magnitude), -1), weights, base+'mix.0')), weights, base+'mix.3')
        scalar, gate = np.split(mix, 2, -1)
        s = norm(s+scalar, weights[base+'norm.weight'], weights[base+'norm.bias'])
        v = v+gate[..., None]*u
    s = norm(s+np.sqrt((v*v).sum(-1)+np.float32(1e-12)))
    i, j = features['bonds'].T
    bond = np.concatenate((s[i]+s[j], abs(s[i]-s[j]), features['bond_geom']), -1)
    i, j, k = features['angles'].T
    angle = np.concatenate((s[j], s[i]+s[k], abs(s[i]-s[k]), features['angle_geom']), -1)
    h,a=features['hb_pairs'].T
    hbd=np.concatenate((s[h]+s[a],abs(s[h]-s[a]),features['hbd_geom']),-1)
    d,h,a=features['hb_triplets'].T
    hba=np.concatenate((s[d],s[h],s[a],features['hba_geom']),-1)
    outputs=dict(bond=np.float32(.01)*linear(silu(linear(bond, weights, 'adapter.bond.0')), weights, 'adapter.bond.2').ravel(),
                angle=np.float32(math.radians(.5))*linear(silu(linear(angle, weights, 'adapter.angle.0')), weights, 'adapter.angle.2').ravel())

    for key,value,scale in [('hbd',hbd,.01),('hba',hba,math.radians(.5))]:
        outputs[key]=np.float32(scale)*linear(silu(linear(value,weights,'adapter.'+key+'.0')),weights,'adapter.'+key+'.2').ravel()
    return outputs
