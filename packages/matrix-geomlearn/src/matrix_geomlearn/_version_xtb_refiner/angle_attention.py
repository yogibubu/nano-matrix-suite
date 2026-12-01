"""Invariant angle-query attention, attached residually to a frozen PCS2 model."""
import math
import torch
from torch import nn


class AngleAttention(nn.Module):
    def __init__(self, hidden=96, width=32, heads=2, max_degrees=1.):
        super().__init__()
        if width % heads:
            raise ValueError('Attention width must be divisible by head count')
        self.heads, self.width = heads, width
        self.max_radians = math.radians(max_degrees)
        self.query = nn.Sequential(nn.Linear(3*hidden+5, width), nn.SiLU(), nn.LayerNorm(width))
        self.key = nn.Linear(hidden, width)
        self.value = nn.Linear(hidden, width)
        self.distance_bias = nn.Sequential(nn.Linear(3,16), nn.SiLU(), nn.Linear(16,heads))
        self.readout = nn.Sequential(nn.Linear(2*width,width), nn.SiLU(), nn.Linear(width,1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, sample, features, orders, uniform=False):
        angles = sample['angles']
        if not angles.numel():
            return features.new_empty(0)
        i,j,k = angles.unbind(1)
        x = sample['source']
        left,right = x[i]-x[j], x[k]-x[j]
        l,r = left.norm(dim=-1), right.norm(dim=-1)
        geometry = torch.stack((nn.functional.cosine_similarity(left,right,dim=-1),
            (l+r)/5.,(l-r).abs()/5.,orders[j,i]+orders[j,k],(orders[j,i]-orders[j,k]).abs()),-1)
        query = self.query(torch.cat((features[j],features[i]+features[k],(features[i]-features[k]).abs(),geometry),-1))
        a,n = len(angles),len(features)
        h,d = self.heads,self.width//self.heads
        keys = self.key(features).reshape(n,h,d)
        values = self.value(features).reshape(n,h,d)
        logits = torch.einsum('ahd,nhd->ahn',query.reshape(a,h,d),keys)/math.sqrt(d)
        distances = torch.cdist(x,x)
        bias_input = torch.stack((distances[j]/5.,(distances[i]+distances[k])/5.,
                                 (distances[i]-distances[k]).abs()/5.),-1)
        logits = logits + self.distance_bias(bias_input).permute(0,2,1)
        mask = sample['batch'][j,None] == sample['batch'][None,:]
        if uniform:
            logits = torch.zeros_like(logits)
        weights = torch.softmax(logits.masked_fill(~mask[:,None,:],-torch.inf),dim=-1)
        context = torch.einsum('ahn,nhd->ahd',weights,values).reshape(a,self.width)
        return self.max_radians*torch.tanh(self.readout(torch.cat((query,context),-1)).squeeze(-1))


class AttentiveRefiner(nn.Module):
    def __init__(self, base, uniform=False):
        super().__init__()
        self.base = base
        self.attention = AngleAttention(hidden=base.hidden)
        self.uniform = uniform

    def encode(self, s):
        return self.base(s['z'],s['mass'],s['descriptors'],s['source'],s['bonds'],s['bond_orders'],
            s['angles'],s['hydrogen_bonds'],s['hydrogen_bond_features'],s['batch'],s['quartets'],return_features=True)

    def forward(self,s,cached=None):
        out = self.encode(s) if cached is None else cached
        correction = self.attention(s,out['node_features'],out['order_matrix'],self.uniform)
        return dict(bond_correction=out['bond_correction'],angle_correction=out['angle_correction']+correction)
