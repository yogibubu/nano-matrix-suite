"""Numeric, operator-bound restart data for expensive Hessian eigensolves."""

from hashlib import sha256
import os
from pathlib import Path

import numpy as np


class HessianSubspace:
    def __init__(self, path, operator_sha256):
        self.path = None if path is None else Path(path)
        self.operator_sha256 = operator_sha256
        self.basis = self.products = None
        self.reused_actions = 0
        if self.path is None or not self.path.exists():
            return
        with np.load(self.path, allow_pickle=False) as archive:
            if str(archive["operator_sha256"]) != operator_sha256:
                raise ValueError("incompatible Hessian subspace operator")
            values = []
            for key in ("basis", "products"):
                value = archive[key]
                if value.dtype.kind != "f" or not np.isfinite(value).all() or sha256(value.tobytes()).hexdigest() != str(archive[key+"_sha256"]):
                    raise ValueError("corrupted Hessian subspace checkpoint")
                values.append(value.copy())
        self.basis, self.products = values
        if self.basis.ndim != 2 or self.products.shape != self.basis.shape or not np.allclose(self.basis@self.basis.T, np.eye(len(self.basis)), atol=1e-8, rtol=0):
            raise ValueError("invalid Hessian subspace basis")

    def lookup(self, vector):
        if self.basis is None:
            return None
        weights = self.basis@vector
        if np.linalg.norm(vector-weights@self.basis) <= 1e-13*max(1., np.linalg.norm(vector)):
            self.reused_actions += 1
            return weights@self.products
        return None

    def capture(self, basis, products, *, persist=False):
        if self.path is None:
            return
        self.basis, self.products = np.asarray(basis).copy(), np.asarray(products).copy()
        if persist:
            self.save()

    def save(self):
        if self.path is None or self.basis is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            # One uncompressed snapshot avoids repeatedly compressing dense
            # Krylov vectors. It replaces its predecessor atomically.
            np.savez(stream, operator_sha256=np.array(self.operator_sha256),
                     basis=self.basis, products=self.products,
                     basis_sha256=np.array(sha256(self.basis.tobytes()).hexdigest()),
                     products_sha256=np.array(sha256(self.products.tobytes()).hexdigest()))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.path)
