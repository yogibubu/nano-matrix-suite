"""Bounded persistent-worker native pair evaluation."""
from collections import deque
from concurrent.futures import wait, FIRST_COMPLETED
import numpy as np

def native_pair_batches(provider, states, needed, pool=None, workers=1, *, completion_order=False, stop=None, batch_size=16):
    """Evaluate bounded groups in parallel, optionally in completion order.

    The native provider owns thread-local contraction workspaces. Only the
    calling thread writes canonical amplitudes and persistent checkpoints.
    Queue at most eight chunks per worker to balance heterogeneous pair costs.
    ``batch_size`` controls task granularity independently of saved journal groups.
    Completion order continuously refills the queue, avoiding a barrier behind
    the slowest chunk. Each pair keeps its original full numerical contraction.
    The default retains input order for callers requiring ordered results.
    A stop predicate halts submission and drains all already submitted work,
    allowing the caller to persist every completed result before its checkpoint.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('positive native pair batch size required')
    # Keep journal/checkpoint groups unchanged when task granularity changes.
    width=16*(8*workers if pool is not None else 1)
    def evaluate(pairs):
        return provider.moments(states[pairs[:,0]],states[pairs[:,1]])
    if pool is None:
        for first in range(0,len(needed),batch_size):
            if stop is not None and stop():break
            pairs=np.asarray(needed[first:first+batch_size],int)
            yield pairs,evaluate(pairs)
        return
    next_start=0
    pending={}
    ordered=deque()
    def submit():
        nonlocal next_start
        pairs=np.asarray(needed[next_start:next_start+batch_size],int)
        next_start+=len(pairs)
        future=pool.submit(evaluate,pairs)
        pending[future]=pairs
        ordered.append(future)
    pair_parts=[];order_parts=[];size=0
    try:
        while (next_start<len(needed) and len(pending)<8*workers
               and (stop is None or not stop())):
            submit()
        while pending:
            ready=(wait(pending,return_when=FIRST_COMPLETED).done if completion_order
                   else (ordered.popleft(),))
            for future in ready:
                pairs=pending.pop(future)
                values=future.result()
                if completion_order:
                    ordered.remove(future)
                pair_parts.append(pairs);order_parts.append(values);size+=len(pairs)
                if next_start<len(needed) and (stop is None or not stop()):
                    submit()
            if size>=width or not pending:
                yield np.concatenate(pair_parts),np.concatenate(order_parts)
                pair_parts=[];order_parts=[];size=0
    finally:
        for future in pending:
            future.cancel()
