"""Parallel window-local WL adaptation and strictly frozen measurement."""
import numpy as np
from numba import njit,prange
from ._quantum_wl_cpu import _energy,_increment
from .occupation_regularization import radial_tangent_scalar


@njit(cache=True,parallel=True)
def advance_replicas(states,energies,biases,low,high,moves,nu,x,keys,coefficients,
        cutoff,edge_max,work,seed,epoch,adaptive,flatness,minimum_visits,check_interval,
        factors,refinements,one_t,elapsed,flat_hist,adaptive_hist,production_hist,moments,beta,accepted,
        observation_stride,observation_states,observation_bins,single_move_count,base_move_count,
        multi_quantum_probability,move_attempts,move_accepts,mode_levels=None,regularization_eta=0.):
    rcount,bins = biases.shape
    levels = np.empty((len(nu),0)) if mode_levels is None else mode_levels
    for r in prange(rcount):
        np.random.seed((seed+104729*r+32452843*epoch)%4294967295)
        state = states[r].copy(); energy = energies[r]
        raw_energy=energy if regularization_eta==0. else _energy(state,nu,x,levels,keys,coefficients)
        linear=0.
        if regularization_eta:
            for i in range(len(nu)):linear+=(nu[i]-x[i,i])*state[i]
        current = min(bins-1,int(energy*bins/edge_max))
        candidate = state.copy()
        active = 0
        if adaptive:
            for b in range(low[r],high[r]):
                active += int(adaptive_hist[r,b]>0)
        for step in range(work[r]):
            is_multi = len(moves)>base_move_count and np.random.random()<multi_quantum_probability
            if is_multi:
                chosen = np.random.randint(base_move_count,len(moves))
            elif len(nu)>1 and base_move_count>single_move_count and np.random.random()<.5:
                chosen = np.random.randint(single_move_count)
            elif len(nu)>1 and base_move_count>single_move_count:
                chosen = np.random.randint(single_move_count,base_move_count)
            else:
                chosen = np.random.randint(base_move_count)
            category = 1 if chosen>=base_move_count else 0
            move_attempts[r,category]+=1
            total = 0; valid = True
            for i in range(len(nu)):
                candidate[i] = state[i]+moves[chosen,i]
                total += candidate[i]
                if candidate[i]<0: valid = False
            if valid and total<=cutoff:
                new_raw = raw_energy+_increment(state,candidate,moves[chosen],nu,x,levels,keys,coefficients)
                new_linear=linear
                if regularization_eta:
                    for i in range(len(nu)):new_linear+=(nu[i]-x[i,i])*moves[chosen,i]
                en=radial_tangent_scalar(new_raw,new_linear,regularization_eta)
                if total==0: en=0.
                nb = min(bins-1,int(max(0.,en)*bins/edge_max))
                if en>=0 and en<edge_max and low[r]<=nb<high[r]:
                    logratio = biases[r,current]-biases[r,nb]
                    if np.log(max(np.random.random(),1e-300))<min(0.,logratio):
                        state[:] = candidate; energy=en; raw_energy=new_raw;linear=new_linear; current=nb; accepted[r]+=1
                        move_accepts[r,category]+=1
            elapsed[r] += 1
            if adaptive:
                if adaptive_hist[r,current]==0:
                    flat_hist[r,:]=0; active+=1
                flat_hist[r,current]+=1; adaptive_hist[r,current]+=1
                biases[r,current]+=factors[r]
                if one_t[r]: factors[r]=active/elapsed[r]
                if elapsed[r]%check_interval==0:
                    raw_energy = _energy(state,nu,x,levels,keys,coefficients)
                    linear=0.
                    for i in range(len(nu)):linear+=(nu[i]-x[i,i])*state[i]
                    energy=radial_tangent_scalar(raw_energy,linear,regularization_eta)
                    minimum=elapsed[r]+1; count=0
                    for b in range(low[r],high[r]):
                        if adaptive_hist[r,b]:
                            minimum=min(minimum,flat_hist[r,b]);count+=flat_hist[r,b]
                    if active>0 and not one_t[r] and minimum>=minimum_visits and minimum>=flatness*count/active:
                        factors[r]*=.5; refinements[r]+=1;flat_hist[r,:]=0
                        if factors[r]<=active/elapsed[r]:
                            one_t[r]=True;factors[r]=active/elapsed[r]
                    offset = biases[r,low[r]]
                    for b in range(low[r],high[r]):biases[r,b]-=offset
            else:
                production_hist[r,current]+=1
                for t in range(len(beta)):
                    w=np.exp(-beta[t]*energy)
                    for order in range(3):
                        moments[r,current,t,order]+=w
                        w*=energy
                if observation_stride>0 and (step+1)%observation_stride==0:
                    index=(step+1)//observation_stride-1
                    observation_states[index,r,:]=state
                    observation_bins[index,r]=current
        states[r]=state;energies[r]=energy
