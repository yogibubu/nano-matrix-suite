"""Exploit exact zero supports of reference columns, without thresholding."""
import numpy as np
from matrix_trinity import ContractedProductRule


class SparseTransformedProductRule(ContractedProductRule):
    def batches(self,*,transform=None,reference=False):
        groups=[]
        if transform is not None:
            transform=np.asarray(transform)
            if transform.ndim!=2 or transform.shape[0]!=self.size or not np.all(np.isfinite(transform)):
                raise ValueError('finite common-basis coefficient columns required')
            table={}
            for j in range(transform.shape[1]):
                mask=transform[:,j]!=0;key=np.packbits(mask).tobytes()
                if key not in table:table[key]=(np.flatnonzero(mask),[])
                table[key][1].append(j)
            for rows,columns in table.values():
                columns=np.array(columns,int)
                groups.append((rows,columns,np.ascontiguousarray(transform[np.ix_(rows,columns)])))
            self.diagnostics['exact_transform_support_groups']=len(groups)
        for b,d,field,ref in super().batches(reference=reference):
            if transform is not None:
                count,modes,_=d.shape;dtype=np.result_type(b,transform)
                bb=np.zeros((count,transform.shape[1]),dtype=dtype)
                dd=np.zeros((count,modes,transform.shape[1]),dtype=dtype)
                for rows,columns,matrix in groups:
                    if not len(rows):continue
                    bb[:,columns]=b[:,rows]@matrix
                    dd[:,:,columns]=(d[:,:,rows].reshape(count*modes,len(rows))@matrix).reshape(count,modes,len(columns))
                b,d=bb,dd
            yield b,d,field,ref
