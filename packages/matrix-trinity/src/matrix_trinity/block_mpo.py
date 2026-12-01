"""Two-site matrix product operator with sparse right-site tensors."""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, eye


class SparseBlockMPO:
    """Represent a real symmetric operator as sparse block product terms.

    The left-site matrices are implicit matrix units. A lower-triangular
    block represents its transpose partner, so only one tensor of each
    pair is stored. Diagonal blocks must be symmetric.
    """

    def __init__(self, dimensions, lower_blocks):
        a, b = dimensions
        if min(a, b) < 2:
            raise ValueError("Two nontrivial site dimensions are required")
        self.dimensions = (a, b)
        self.shape = (a * b, a * b)
        self._blocks = {}
        for (row, column), block in lower_blocks.items():
            if not 0 <= column <= row < a or block.shape != (b, b):
                raise ValueError("An MPO block differs from the site dimensions")
            if np.iscomplexobj(block.data):
                raise ValueError("Real MPO blocks are required")
            self._blocks[row, column] = csr_matrix(block, dtype=float)

    def __matmul__(self, vector):
        a, b = self.dimensions
        x = np.asarray(vector, dtype=float)
        tiles = x.reshape(a, b, -1)
        out = np.zeros_like(tiles)
        for (i, j), block in self._blocks.items():
            out[i] += block @ tiles[j]
            if i != j:
                out[j] += block.T @ tiles[i]
        return out.reshape(x.shape)

    def diagonal(self):
        a, b = self.dimensions
        diagonal = np.zeros((a, b))
        for (i, j), block in self._blocks.items():
            if i == j:
                diagonal[i] = block.diagonal()
        return diagonal.ravel()

    def principal(self, indices):
        """Materialize just the principal subspace specified by indices."""
        a, b = self.dimensions
        sites, modes = np.divmod(np.asarray(indices, dtype=int), b)
        positions = [np.flatnonzero(sites == i) for i in range(a)]
        result = np.zeros((len(indices), len(indices)))
        for (i, j), block in self._blocks.items():
            rows, columns = positions[i], positions[j]
            if rows.size and columns.size:
                tile = block[modes[rows]][:, modes[columns]].toarray()
                result[np.ix_(rows, columns)] = tile
                if i != j:
                    result[np.ix_(columns, rows)] = tile.T
        return result

    def sample_relative_couplings(self, shift, *, stride, detuning_floor):
        """Sample row-strided off-diagonal couplings for preconditioner sizing."""
        a, b = self.dimensions
        if stride < 1 or detuning_floor <= 0:
            raise ValueError("Positive sampling stride and detuning floor are required")
        detuning = np.maximum(np.abs(self.diagonal() - shift), detuning_floor)
        samples = []
        for (i, j), block in self._blocks.items():
            offsets = np.arange((i + 3 * j) % stride, b, stride)
            entries = block[offsets].tocoo()
            rows = i * b + offsets[entries.row]
            cols = j * b + entries.col
            keep = rows != cols
            ratio = np.abs(entries.data[keep]) / np.sqrt(
                detuning[rows[keep]] * detuning[cols[keep]]
            )
            samples.append(ratio)
            if i != j:
                samples.append(ratio)
        if not samples:
            return np.empty(0)
        return np.concatenate(samples)

    def shifted_sparse(self, shift, *, indices=None, relative_threshold=0.0, detuning_floor=1.0):
        """Extract sparse shifted coefficients for a seed or a preconditioner.

        Keep the diagonal and couplings larger than the requested fraction
        of the geometric mean of the two diagonal detunings. The threshold
        affects only the returned sparse approximation.
        """
        if not np.isfinite(shift) or not np.isfinite(relative_threshold) or relative_threshold < 0:
            raise ValueError("The shift and nonnegative threshold must be finite")
        if not np.isfinite(detuning_floor) or detuning_floor <= 0:
            raise ValueError("The detuning floor must be finite and positive")
        a, b = self.dimensions
        size = a * b
        if indices is None:
            local = np.arange(size)
        else:
            indices = np.asarray(indices, dtype=int)
            if (indices.ndim != 1 or not len(indices) or np.any(indices < 0)
                    or np.any(indices >= size) or len(np.unique(indices)) != len(indices)):
                raise ValueError("Expected distinct valid product indices")
            local = np.full(size, -1)
            local[indices] = np.arange(len(indices))
        positions = [np.flatnonzero(local[i * b:(i + 1) * b] >= 0) for i in range(a)]
        detuning = np.maximum(np.abs(self.diagonal() - shift), detuning_floor)
        if indices is not None:
            detuning = detuning[indices]
            size = len(indices)
        rows, columns, values = [], [], []
        for (i, j), block in self._blocks.items():
            ip, jp = positions[i], positions[j]
            if not ip.size or not jp.size:
                continue
            stored = (block if indices is None else block[ip][:, jp]).tocoo()
            row = local[i * b + ip[stored.row]]
            col = local[j * b + jp[stored.col]]
            keep = (
                (row == col)
                | (np.abs(stored.data) >= relative_threshold * np.sqrt(detuning[row] * detuning[col]))
            )
            row, col, data = row[keep], col[keep], stored.data[keep]
            rows.append(row)
            columns.append(col)
            values.append(data)
            if i != j:
                rows.append(col)
                columns.append(row)
                values.append(data)
        shifted = -shift * eye(size, format="csc")
        if values:
            operator = coo_matrix(
                (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                shape=(size, size),
            )
            shifted += operator.tocsc()
        return shifted

    def project_one_site(self, isometry, left, shift, dtype):
        """Contract an exterior isometry and build only the local matrix."""
        a, b = self.dimensions
        rank = isometry.shape[1]
        size = (a if left else b) * rank
        result = np.zeros((size, size), dtype=dtype, order="F")
        if left:
            for (i, j), block in self._blocks.items():
                rows = slice(i * rank, (i + 1) * rank)
                cols = slice(j * rank, (j + 1) * rank)
                tile = isometry.T @ (block @ isometry)
                if i == j:
                    tile.flat[::rank + 1] -= shift
                result[rows, cols] = tile
                if i != j:
                    result[cols, rows] = tile.T
            for i in range(a):
                if (i, i) not in self._blocks:
                    ix = np.arange(i * rank, (i + 1) * rank)
                    result[ix, ix] = -shift
            return result

        for start in range(0, b, 32):
            stop = min(start + 32, b)
            width = stop - start
            tiles = np.zeros((a, a, width, b))
            for (i, j), block in self._blocks.items():
                tiles[i, j] = block[start:stop].toarray()
                if i != j:
                    tiles[j, i] = block[:, start:stop].T.toarray()
            work = (isometry.T @ tiles.reshape(a, -1)).reshape(rank, a, width, b)
            projected = isometry.T @ work.transpose(1, 0, 2, 3).reshape(a, -1)
            projected = projected.reshape(rank, rank, width, b)
            for i in range(rank):
                tile = projected[:, i].transpose(0, 2, 1).reshape(size, width)
                first = i * b + start
                tile[first:first + width].flat[::width + 1] -= shift
                result[:, first:first + width] = tile
        return result
