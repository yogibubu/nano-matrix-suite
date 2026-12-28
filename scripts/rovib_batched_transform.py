"""Contract derivative batches as one GEMM, preserving the base quadrature."""
import numpy as np
from matrix_trinity import ContractedProductRule


class BatchedContractedProductRule(ContractedProductRule):
    def batches(self,*,transform=None,reference=False):
        if transform is not None:
            transform=np.asarray(transform)
            if transform.ndim!=2 or transform.shape[0]!=self.size or not np.all(np.isfinite(transform)):
                raise ValueError('finite common-basis coefficient columns required')
        for b,d,field,ref in super().batches(reference=reference):
            if transform is not None:
                count,modes,size=d.shape
                b=b@transform
                d=(d.reshape(count*modes,size)@transform).reshape(count,modes,transform.shape[1])
            yield b,d,field,ref
