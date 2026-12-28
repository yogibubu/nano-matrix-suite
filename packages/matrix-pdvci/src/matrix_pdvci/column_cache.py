"""Bounded raw-column reuse, retaining operator identity until eviction."""
from collections import OrderedDict
import sys


class ColumnCache:
    def __init__(self,maximum_bytes=64*1024**2):
        if isinstance(maximum_bytes,bool) or not isinstance(maximum_bytes,int) or maximum_bytes<0:
            raise ValueError('column cache budget must be a nonnegative integer')
        self.maximum_bytes=maximum_bytes;self.bytes=0;self.entries=OrderedDict();self.evictions=0

    def __len__(self):return len(self.entries)

    def clear(self):
        self.entries.clear();self.bytes=0

    def get_column(self,polynomial,state):
        key=(id(polynomial),state)
        old=self.entries.get(key)
        if old is not None:
            self.entries.move_to_end(key);return old[1]
        column=polynomial.connected_column(state)
        # Conservative owned-container estimate; shared occupation integers
        # are counted again. This is a cache budget, not total process RSS.
        cost=256+sys.getsizeof(column)+sys.getsizeof(state)
        cost+=sum(sys.getsizeof(n)+sum(sys.getsizeof(i) for i in n)+sys.getsizeof(v)
                  for n,v in column.items())
        if cost<=self.maximum_bytes:
            while self.entries and self.bytes+cost>self.maximum_bytes:
                _,entry=self.entries.popitem(last=False);self.bytes-=entry[2];self.evictions+=1
            self.entries[key]=(polynomial,column,cost);self.bytes+=cost
        return column
