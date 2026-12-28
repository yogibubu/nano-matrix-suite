"""Two-site vibrational DMRG for finite products of modal bases.

The operator is a sum of products of local modal matrices, in cm^-1.
Excited roots are followed using a reference MPS and a bounded local
Davidson solve. The global residual qualifies the resulting state.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np


@contextmanager
def _checkpoint_lock(path):
    if path is None:
        yield
        return
    import fcntl

    path = Path(str(path) + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"DMRG checkpoint already in use: {path}") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _single_checkpoint_writer(function):
    @wraps(function)
    def call(*args, **kwargs):
        with _checkpoint_lock(kwargs.get("checkpoint")):
            return function(*args, **kwargs)

    return call


def _backend():
    try:
        import quimb.tensor as qtn
    except ImportError as error:
        raise ImportError("Install matrix-trinity[tensor] to use tensor trains") from error
    return qtn


@dataclass(frozen=True)
class TensorProductTerm:
    coefficient: complex
    factors: tuple

    def __post_init__(self):
        factors = tuple(np.array(x, copy=True) for x in self.factors)
        if len(factors) < 2 or any(
            x.ndim != 2 or x.shape[0] != x.shape[1] or not np.all(np.isfinite(x)) for x in factors
        ):
            raise ValueError("Finite square modal factors on at least two sites required")
        if not np.isfinite(self.coefficient):
            raise ValueError("Invalid coefficient")
        for x in factors:
            x.flags.writeable = False
        object.__setattr__(self, "factors", factors)


def compressed_product_sum_mpo(
    terms,
    *,
    operator_error_tolerance=1e-7,
    maximum_bond=None,
    maximum_workspace_bytes=4 * 1024**3,
    checkpoint=None,
    callback=None,
    suffix_norm="frobenius",
):
    """Stream shared operator suffixes into a compressed tensor train.

    Never allocates the square copy bond of a sum-of-products MPO. Weighted
    rank-revealing Gram--Schmidt factors each unfolding. The reported sum of
    Frobenius residual bounds includes the norms of its remaining suffixes,
    and therefore bounds the full operator error (also its spectral norm).
    """
    from scipy.linalg.blas import get_blas_funcs

    qtn = _backend()
    if suffix_norm not in {"frobenius", "spectral"}:
        raise ValueError("Explicit Frobenius or spectral suffix norm required")
    terms = tuple(terms)
    if not terms or operator_error_tolerance <= 0 or maximum_bond is not None and maximum_bond < 1:
        raise ValueError("Invalid compressed operator request")
    dims = tuple(a.shape[0] for a in terms[0].factors)
    length = len(dims)
    banks = [{} for _ in dims]
    factors = [[] for _ in dims]
    paths = []
    digest = hashlib.sha256(repr((operator_error_tolerance, maximum_bond)).encode())
    if suffix_norm != "frobenius":
        digest.update(suffix_norm.encode())
    dtype = np.result_type(
        *[a.dtype for t in terms for a in t.factors],
        *[np.asarray(t.coefficient).dtype for t in terms],
    )
    for term in terms:
        if tuple(a.shape[0] for a in term.factors) != dims:
            raise ValueError("Inconsistent modal dimensions")
        ids = []
        digest.update(np.asarray(term.coefficient, dtype=complex).tobytes())
        for i, a in enumerate(term.factors):
            a = np.ascontiguousarray(a, dtype=dtype)
            key = a.tobytes()
            digest.update(key)
            if key not in banks[i]:
                banks[i][key] = len(factors[i])
                factors[i].append(a)
            ids.append(banks[i][key])
        paths.append(tuple(ids))
    signature = digest.hexdigest()
    spectral_norms = (
        [[np.linalg.norm(a, ord=2) for a in bank] for bank in factors]
        if suffix_norm == "spectral" else None
    )
    arrays = []
    records = []
    start = 0
    carry = np.array([[t.coefficient for t in terms]], dtype=dtype)
    saved_path = None if checkpoint is None else Path(checkpoint)
    if saved_path is not None and saved_path.exists():
        with saved_path.open("rb") as f:
            saved = pickle.load(f)
        if saved["signature"] != signature:
            raise ValueError("MPO construction checkpoint mismatch")
        arrays = saved["arrays"]
        records = saved["records"]
        start = saved["next_site"]
        carry = saved["carry"]
        paths = saved["paths"]
    for i in range(start, length):
        next_paths = sorted({p[1:] for p in paths})
        lookup = {p: j for j, p in enumerate(next_paths)}
        left = carry.shape[0]
        rows = left * dims[i] ** 2
        cols = len(next_paths)
        workspace = 4 * rows * cols * np.dtype(dtype).itemsize
        if workspace > maximum_workspace_bytes:
            raise MemoryError("Compressed MPO unfolding exceeds workspace budget")
        matrix = np.zeros((rows, cols), dtype=dtype, order="F")
        for j, p in enumerate(paths):
            matrix[:, lookup[p[1:]]] += (
                carry[:, j, None] * factors[i][p[0]].ravel()[None, :]
            ).ravel()
        if i == length - 1:
            core = matrix[:, 0].reshape(left, dims[i], dims[i])
            arrays.append(core)
            error = 0.0
            rank = 1
            carry = np.ones((1, 1), dtype=dtype)
        else:
            weights = np.ones(cols)
            for j, p in enumerate(next_paths):
                for k, index in enumerate(p, i + 1):
                    # The residual prefix has a Frobenius bound. For each
                    # product suffix its spectral norm gives the tighter
                    # valid operator-norm bound, without a sqrt(d) penalty
                    # for every identity site. The default retains the
                    # historical Frobenius certificate and checkpoints.
                    weights[j] *= (spectral_norms[k][index] if spectral_norms is not None
                                   else np.linalg.norm(factors[k][index]))
            residual = matrix.copy(order="F")
            vectors = []
            projections = []
            limit = min(rows, cols) if maximum_bond is None else min(rows, cols, maximum_bond)
            ger = get_blas_funcs("geru" if np.iscomplexobj(matrix) else "ger", (matrix,))
            target = operator_error_tolerance / length
            while True:
                norms = np.linalg.norm(residual, axis=0)
                error = float(norms @ weights)
                if vectors and (error <= target or len(vectors) >= limit):
                    break
                column = int(np.argmax(norms * weights))
                q = residual[:, column].copy()
                if vectors:
                    basis = np.column_stack(vectors)
                    for _ in range(2):
                        q -= basis @ (basis.conj().T @ q)
                norm = np.linalg.norm(q)
                if norm <= np.finfo(float).eps * max(1.0, np.linalg.norm(matrix)):
                    if not vectors:
                        q = np.zeros(rows, dtype=dtype)
                        q[0] = 1
                        vectors.append(q)
                        projections.append(np.zeros(cols, dtype=dtype))
                    break
                q /= norm
                row = q.conj() @ residual
                vectors.append(q)
                projections.append(row)
                residual = ger(-1.0, q, row, a=residual, overwrite_a=1)
                if len(vectors) % 32 == 0:
                    basis = np.column_stack(vectors)
                    projection = basis.conj().T @ matrix
                    projections = list(projection)
                    residual = np.array(matrix - basis @ projection, order="F")
            basis = np.column_stack(vectors)
            carry = basis.conj().T @ matrix
            error = float(np.linalg.norm(matrix - basis @ carry, axis=0) @ weights)
            rank = basis.shape[1]
            core = basis.reshape(left, dims[i], dims[i], rank).transpose(0, 3, 1, 2)
            arrays.append(core[0] if i == 0 else core)
        records.append(
            dict(
                site=i,
                bond=rank,
                operator_error_bound=error,
                unfolding_shape=[rows, cols],
                workspace_budgeted_bytes=workspace,
            )
        )
        paths = next_paths
        if callback is not None:
            callback(records[-1])
        if saved_path is not None:
            saved_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = saved_path.with_suffix(".tmp")
            with temporary.open("wb") as f:
                pickle.dump(
                    dict(
                        signature=signature,
                        arrays=arrays,
                        records=records,
                        next_site=i + 1,
                        carry=carry,
                        paths=paths,
                    ),
                    f,
                    pickle.HIGHEST_PROTOCOL,
                )
            temporary.replace(saved_path)
    error = sum(r["operator_error_bound"] for r in records)
    operator = qtn.MatrixProductOperator(arrays, shape="lrud")
    return operator, dict(
        operator_error_bound=error,
        qualified=error <= operator_error_tolerance,
        requested_operator_error=operator_error_tolerance,
        suffix_norm=suffix_norm,
        maximum_bond=operator.max_bond(),
        records=records,
        operator_parameters=sum(a.size for a in arrays),
        uses_full_product_allocation=False,
    )

def exact_product_sum_mpo(terms, *, maximum_workspace_bytes=4*1024**3,
        checkpoint=None, callback=None):
    """Factor a product sum algebraically, with no numerical rank truncation.

    At each cut, a bipartite vertex cover factors the sparse coefficient
    matrix by selected rows and columns. Each original entry belongs to
    exactly one selected row or column, so no small coefficient is dropped.
    Unlike Frobenius-canonical compression, identity strings do not generate
    exponentially large prefix norms. Floating-point addition remains
    explicit; zero truncation error is not a claim of exact arithmetic.
    """
    import networkx as nx
    qtn=_backend();terms=tuple(terms)
    if not terms:raise ValueError('nonempty product sum required')
    dims=tuple(a.shape[0] for a in terms[0].factors);length=len(dims)
    dtype=np.result_type(*[a.dtype for t in terms for a in t.factors],
        *[np.asarray(t.coefficient).dtype for t in terms])
    banks=[{} for _ in dims];factors=[[] for _ in dims];words={}
    digest=hashlib.sha256(b'exact_product_sum_mpo.vertex_cover.v1')
    for t in terms:
        if tuple(a.shape[0] for a in t.factors)!=dims:raise ValueError('inconsistent modal dimensions')
        ids=[];digest.update(np.asarray(t.coefficient,dtype=complex).tobytes())
        for k,a in enumerate(t.factors):
            a=np.ascontiguousarray(a,dtype=dtype);key=a.tobytes();digest.update(key)
            if key not in banks[k]:banks[k][key]=len(factors[k]);factors[k].append(a)
            ids.append(banks[k][key])
        key=(0,tuple(ids));words[key]=words.get(key,0)+t.coefficient
    signature=digest.hexdigest();arrays=[];records=[];start=0;left=1
    path=None if checkpoint is None else Path(checkpoint)
    if path is not None and path.exists():
        with path.open('rb') as f:saved=pickle.load(f)
        if saved['signature']!=signature:raise ValueError('exact MPO checkpoint mismatch')
        arrays=saved['arrays'];records=saved['records'];words=saved['words'];start=saved['next_site'];left=saved['left']
    for k in range(start,length):
        edges={}
        for (bond,word),coefficient in words.items():
            if coefficient==0:continue
            row=(bond,word[0]);suffix=word[1:];key=(row,suffix)
            edges[key]=edges.get(key,0)+coefficient
        edges={key:c for key,c in edges.items() if c!=0}
        if k==length-1:
            core=np.zeros((left,1,dims[k],dims[k]),dtype=dtype)
            for ((bond,op),suffix),coefficient in edges.items():core[bond,0]+=coefficient*factors[k][op]
            right=1;words={}
        else:
            rows=sorted({row for row,suffix in edges});suffixes=sorted({suffix for row,suffix in edges})
            graph=nx.Graph();row_nodes={row:('r',j) for j,row in enumerate(rows)}
            col_nodes={word:('c',j) for j,word in enumerate(suffixes)}
            graph.add_nodes_from(row_nodes.values(),bipartite=0);graph.add_nodes_from(col_nodes.values(),bipartite=1)
            graph.add_edges_from((row_nodes[row],col_nodes[word]) for row,word in edges)
            matching=nx.algorithms.bipartite.maximum_matching(graph,top_nodes=set(row_nodes.values()))
            # One alternating-path search constructs Konig's cover. The
            # generic per-vertex connectivity routine repeats this search
            # for every suffix and dominates long molecular strings.
            from collections import deque
            upper=set(row_nodes.values());reached=upper-set(matching);queue=deque(reached)
            while queue:
                node=queue.popleft()
                if node in upper:
                    neighbours=(other for other in graph[node] if matching.get(node)!=other)
                else:
                    neighbours=() if node not in matching else (matching[node],)
                for other in neighbours:
                    if other not in reached:reached.add(other);queue.append(other)
            cover=(upper-reached)|(reached-upper)
            if len(cover)!=len(matching)//2 or any(a not in cover and b not in cover for a,b in graph.edges):
                raise ArithmeticError('invalid exact operator vertex cover')
            picked_rows=[row for row in rows if row_nodes[row] in cover]
            picked_cols=[word for word in suffixes if col_nodes[word] in cover]
            right=len(picked_rows)+len(picked_cols)
            required=(sum(a.nbytes for a in arrays)+left*right*dims[k]**2*np.dtype(dtype).itemsize)*4
            if required>maximum_workspace_bytes:raise MemoryError('exact operator tensor exceeds workspace budget')
            core=np.zeros((left,right,dims[k],dims[k]),dtype=dtype);words={}
            row_index={row:j for j,row in enumerate(picked_rows)}
            col_index={word:len(picked_rows)+j for j,word in enumerate(picked_cols)}
            for (bond,op),j in row_index.items():core[bond,j]+=factors[k][op]
            for (row,word),coefficient in edges.items():
                if row in row_index:
                    key=(row_index[row],word);words[key]=words.get(key,0)+coefficient
                else:
                    j=col_index[word];bond,op=row;core[bond,j]+=coefficient*factors[k][op]
            for word,j in col_index.items():words[j,word]=1.
        arrays.append(core[0,0] if length==1 else core[0] if k==0 else core[:,0] if k==length-1 else core)
        record=dict(site=k,bond=right,symbolic_entries=len(edges),operator_truncation_error_bound=0.,
            stored_bytes=sum(a.nbytes for a in arrays));records.append(record)
        left=right
        if callback:callback(record)
        if path is not None:
            path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.tmp')
            with temporary.open('wb') as f:pickle.dump(dict(signature=signature,arrays=arrays,records=records,
                words=words,next_site=k+1,left=left),f,pickle.HIGHEST_PROTOCOL)
            temporary.replace(path)
    operator=qtn.MatrixProductOperator(arrays,shape='lrud')
    return operator,dict(qualified=True,operator_error_bound=0.,operator_truncation_error_bound=0.,
        construction='exact bipartite vertex-cover factorization',coefficient_pruning_used=False,
        floating_point_arithmetic=True,maximum_bond=operator.max_bond(),records=records,
        operator_parameters=sum(a.size for a in arrays),uses_full_product_allocation=False)



@dataclass(frozen=True)
class TensorTrainSettings:
    bond_dimensions: tuple = (4, 8, 16, 32)
    sweeps_per_rank: int = 6
    energy_tolerance_cm: float = 0.01
    residual_tolerance_cm: float = 0.1
    truncation_cutoff: float = 1e-12
    ground_local_tolerance: float = 1e-10
    ground_local_krylov_dimension: int = 20
    excited_local_tolerance: float = 1e-7
    warmup_sweeps: int | None = None
    checkpoint_local_updates: bool = True

    def __post_init__(self):
        if (
            not self.bond_dimensions
            or any(r < 1 for r in self.bond_dimensions)
            or any(a >= b for a, b in zip(self.bond_dimensions, self.bond_dimensions[1:]))
            or self.sweeps_per_rank < 1
            or min(self.energy_tolerance_cm, self.residual_tolerance_cm) <= 0
            or self.truncation_cutoff < 0
            or not 0 < self.ground_local_tolerance < 1
            or type(self.ground_local_krylov_dimension) is not int
            or self.ground_local_krylov_dimension < 2
            or not 0 < self.excited_local_tolerance < 1
            or (
                self.warmup_sweeps is not None
                and not 1 <= self.warmup_sweeps <= self.sweeps_per_rank
            )
        ):
            raise ValueError("Invalid tensor-train convergence settings")


def _cores(state):
    state = state.copy()
    state.permute_arrays("lpr")
    out = []
    for i, a in enumerate(state.arrays):
        out.append(a[None, :, :] if i == 0 else a[:, :, None] if i == state.L - 1 else a.copy())
    return out


def _left_b(e, c, b):
    return np.einsum("ab,apc,bpd->cd", e, c.conj(), b, optimize=True)


def _right_b(e, c, b):
    return np.einsum("apc,bpd,cd->ab", c.conj(), b, e, optimize=True)


def _operator_signature(operator):
    digest = hashlib.sha256()
    for a in operator.arrays:
        a = np.ascontiguousarray(a)
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def _local_operator_diagonal(operator):
    """Contract the effective tensor-network diagonal without a dense matrix."""
    if isinstance(operator, np.ndarray):
        return np.diag(operator)
    from scipy import sparse

    if sparse.issparse(operator):
        return np.asarray(operator.diagonal()).ravel()
    stored = getattr(operator, "A", None)
    if stored is not None and hasattr(stored, "diagonal"):
        return np.asarray(stored.diagonal()).ravel()
    if all(hasattr(operator, k) for k in ("_tensors", "left_inds", "right_inds")):
        qtn = _backend()
        network = qtn.TensorNetwork([t.copy() for t in operator._tensors])
        network.reindex_(dict(zip(operator.right_inds, operator.left_inds)))
        diagonal = network.contract(output_inds=operator.left_inds, optimize="greedy").data.ravel()
        return diagonal.conj() if getattr(operator, "is_conj", False) else diagonal
    return None


def _pack_two_site_operator(operator, maximum_bytes=192 * 1024**2):
    """Cache the two environment contractions for repeated local H actions."""
    from scipy.sparse.linalg import LinearOperator

    tensors = getattr(operator, "_tensors", ())
    if len(tensors) != 4 or getattr(operator, "is_conj", False):
        return operator, None
    left = next((t for t in tensors if "_LEFT" in t.tags), None)
    right = next((t for t in tensors if "_RIGHT" in t.tags), None)
    if left is None or right is None:
        return operator, None
    middle = [t for t in tensors if t is not left and t is not right]
    bra, ket = tuple(operator.left_inds), tuple(operator.right_inds)
    if len(bra) != 4 or len(ket) != 4:
        return operator, None
    shared = lambda x, y: set(x.inds).intersection(y.inds)
    first, second = middle
    if not shared(left, first):
        first, second = second, first
    link_left, link_mid, link_right = (
        shared(left, first),
        shared(first, second),
        shared(second, right),
    )
    if any(len(group) != 1 for group in (link_left, link_mid, link_right)):
        return operator, None
    w, v, z = [next(iter(group)) for group in (link_left, link_mid, link_right)]

    def external(order, tensor):
        return next(index for index in order if index in tensor.inds)

    a, p, q, c = [external(bra, t) for t in (left, first, second, right)]
    b, d, e, k = [external(ket, t) for t in (left, first, second, right)]
    left_array = np.asarray(left.transpose(a, w, b).data)
    first_array = np.asarray(first.transpose(w, v, p, d).data)
    second_array = np.asarray(second.transpose(v, z, q, e).data)
    right_array = np.asarray(right.transpose(c, z, k).data)
    na, _, nb = left_array.shape
    _, nv, np_, nd = first_array.shape
    _, _, nq, ne = second_array.shape
    nc, _, nk = right_array.shape
    dtype = np.result_type(left_array, first_array, second_array, right_array)
    left_size = na * nv * np_ * nb * nd
    right_size = nv * ne * nk * nq * nc
    work_size = na * nv * np_ * ne * nk
    if dtype.itemsize * (2 * (left_size + right_size + work_size)) > maximum_bytes:
        return operator, None
    lpack = np.einsum("awb,wvpd->avpbd", left_array, first_array, optimize=True)
    rpack = np.einsum("vzqe,czk->vekqc", second_array, right_array, optimize=True)
    ld = np.einsum("avpap->avp", lpack)
    rd = np.einsum("vqcqc->vqc", rpack)
    diagonal = np.einsum("avp,vqc->apqc", ld, rd, optimize=True)
    lmat = np.ascontiguousarray(lpack).reshape(na * nv * np_, nb * nd)
    rmat = np.ascontiguousarray(rpack).reshape(nv * ne * nk, nq * nc)
    ket_order = [ket.index(ix) for ix in (b, d, e, k)]
    bra_order = [(a, p, q, c).index(ix) for ix in bra]
    ket_shape = tuple(dict(zip((b, d, e, k), (nb, nd, ne, nk)))[ix] for ix in ket)

    def action(vector):
        x = np.asarray(vector).reshape(ket_shape).transpose(ket_order)
        temp = (lmat @ x.reshape(nb * nd, ne * nk)).reshape(na, nv, np_, ne, nk)
        blocks = np.ascontiguousarray(temp.transpose(0, 2, 1, 3, 4)).reshape(na * np_, -1)
        return (blocks @ rmat).reshape(na, np_, nq, nc).transpose(bra_order).ravel()

    return LinearOperator(operator.shape, matvec=action, dtype=dtype), diagonal.transpose(
        bra_order
    ).ravel()


def _local_target_davidson(
    operator, previous, *, maximum_actions=24, relative_tolerance=1e-7, test_vector=None
):
    """Bounded single-target local optimization with no squared Hamiltonian.

    Count actual local H actions, not outer eigensolver iterations. The
    incoming state remains an admissible fallback. Fixed-overlap assignment
    follows its branch, while diagonal preconditioning enriches one direction
    at a time. Only the outer original-H residual can qualify a spectrum.
    """
    from scipy.sparse.linalg import aslinearoperator

    packed, cached_diagonal = _pack_two_site_operator(operator)
    h = aslinearoperator(packed)
    x = np.asarray(previous).ravel().copy()
    if (
        maximum_actions < 2
        or relative_tolerance <= 0
        or not np.isfinite(x).all()
        or np.linalg.norm(x) == 0
    ):
        raise ValueError("Invalid local optimization budget")
    x /= np.linalg.norm(x)
    anchor = x if test_vector is None else np.asarray(test_vector).ravel().copy()
    if anchor.shape != x.shape or not np.isfinite(anchor).all() or np.linalg.norm(anchor) < 1e-12:
        raise ValueError("The projected reference state vanishes or differs in dimension")
    anchor = anchor / np.linalg.norm(anchor)
    hx = h @ x
    incoming_energy = float(np.real(np.vdot(x, hx)))
    incoming_residual = float(np.linalg.norm(hx - incoming_energy * x))
    reference_weight = float(abs(np.vdot(anchor, x)) ** 2)
    if reference_weight > 0.5 and incoming_residual <= relative_tolerance * max(
        1.0, np.linalg.norm(hx)
    ):
        return (
            incoming_energy,
            x,
            dict(
                vector_actions=1,
                residual_norm=incoming_residual,
                history=[],
                strategy="qualified incoming local vector",
            ),
        )
    dtype = np.result_type(hx, x, anchor)
    vectors = np.empty((x.size, maximum_actions), dtype=dtype, order="F")
    images = np.empty_like(vectors, order="F")
    projected = np.empty((maximum_actions, maximum_actions), dtype=dtype)
    anchor_projection = np.empty(maximum_actions, dtype=dtype)
    actions = 0

    def append(vector, image):
        nonlocal actions
        vectors[:, actions] = vector
        images[:, actions] = image
        column = vectors[:, : actions + 1].conj().T @ image
        projected[: actions + 1, actions] = column
        projected[actions, : actions + 1] = column.conj()
        projected[actions, actions] = column[-1].real
        anchor_projection[actions] = np.vdot(anchor, vector)
        actions += 1

    append(x, hx)
    extra = anchor - x * np.vdot(x, anchor)
    extra_norm = np.linalg.norm(extra)
    if extra_norm > 1e-10:
        extra /= extra_norm
        append(extra, h @ extra)
    best = (incoming_residual, incoming_energy, x.copy())
    records = []
    diagonal = None
    diagonal_ready = False
    while True:
        v, av = vectors[:, :actions], images[:, :actions]
        e, c = np.linalg.eigh(projected[:actions, :actions])
        overlap = abs(anchor_projection[:actions] @ c) ** 2
        root = int(np.argmax(overlap))
        u = v @ c[:, root]
        au = av @ c[:, root]
        theta = float(np.real(e[root]))
        r = au - theta * u
        rn = float(np.linalg.norm(r))
        score = float(overlap[root])
        record = dict(
            vector_actions=actions, residual_norm=rn, reference_weight=score, energy=theta
        )
        records.append(record)
        # Never replace the incoming state by a worse local residual at
        # exhausted budget. No convergence claim is made for that fallback.
        if rn < best[0]:
            best = (rn, theta, u.copy())
        threshold = relative_tolerance * max(1.0, float(np.linalg.norm(au)))
        if rn <= threshold or actions >= maximum_actions:
            break
        if not diagonal_ready:
            diagonal = (
                cached_diagonal
                if cached_diagonal is not None
                else _local_operator_diagonal(operator)
            )
            if diagonal is not None:
                diagonal = np.real(np.asarray(diagonal))
            diagonal_ready = True
        if diagonal is None:
            direction = -r
        else:
            den = diagonal - theta
            floor = max(1e-8, 0.01 * rn)
            den = np.where(abs(den) < floor, np.where(den < 0, -floor, floor), den)
            z = r / den
            y = u / den
            value = np.vdot(u, y)
            direction = -z
            if abs(value) > 1e-14 * max(1.0, np.linalg.norm(y)):
                direction += y * (np.vdot(u, z) / value)
        for _ in range(2):
            direction -= v @ (v.conj().T @ direction)
        norm = np.linalg.norm(direction)
        if norm < 1e-12:
            direction = -r
            for _ in range(2):
                direction -= v @ (v.conj().T @ direction)
            norm = np.linalg.norm(direction)
        if norm < 1e-12:
            break
        direction /= norm
        append(direction, h @ direction)
    return (
        best[1],
        best[2],
        dict(
            vector_actions=actions,
            residual_norm=best[0],
            history=records,
            strategy="bounded single-target Davidson",
        ),
    )


class _ReferenceOverlapCache:
    """Moving left/right overlaps with one immutable global test MPS."""

    def __init__(self, reference):
        self.reference = _cores(reference)
        self.direction = None
        self.left = None
        self.right = None
        self.contractions = 0

    def prepare(self, state, direction):
        if self.direction == direction:
            return
        c = _cores(state)
        length = len(c)
        self.left = [None] * (length + 1)
        self.right = [None] * (length + 1)
        self.left[0] = np.ones((1, 1))
        self.right[length] = np.ones((1, 1))
        for i in range(length):
            self.left[i + 1] = _left_b(self.left[i], c[i], self.reference[i])
            self.contractions += 1
        for i in range(length - 1, -1, -1):
            self.right[i] = _right_b(self.right[i + 1], c[i], self.reference[i])
            self.contractions += 1
        self.direction = direction

    def update(self, state, site, sites):
        c = _cores(state)
        if self.direction == "right":
            self.left[site + 1] = _left_b(self.left[site], c[site], self.reference[site])
        else:
            j = site + sites - 1
            self.right[j] = _right_b(self.right[j + 1], c[j], self.reference[j])
        self.contractions += 1


def _project_mps_reference(state, reference, site, sites=1, overlap_cache=None):
    """Project a fixed test MPS into the current local renormalized basis.

    This implements global maximum-overlap following, rather than replacing
    the reference by the preceding local tensor. Partial overlap contractions
    work for one- and two-site updates without constructing a product vector.
    """
    if sites not in (1, 2) or not 0 <= site <= state.L - sites or reference.L != state.L:
        raise ValueError("Compatible reference and one/two-site center required")
    c, b = _cores(state), (_cores(reference) if overlap_cache is None else overlap_cache.reference)
    if any(x.shape[1] != y.shape[1] for x, y in zip(c, b)):
        raise ValueError("Reference modal dimensions differ")
    left = np.ones((1, 1))
    right = np.ones((1, 1))
    if overlap_cache is None:
        for i in range(site):
            left = _left_b(left, c[i], b[i])
        for i in range(state.L - 1, site + sites - 1, -1):
            right = _right_b(right, c[i], b[i])
    else:
        left = overlap_cache.left[site]
        right = overlap_cache.right[site + sites]
    if sites == 1:
        local = np.einsum("ab,bpd,cd->apc", left, b[site], right, optimize=True)
    else:
        local = np.einsum("ab,bpd,dqe,ce->apqc", left, b[site], b[site + 1], right, optimize=True)
    standard = []
    if site > 0:
        standard.append(state.bond(site - 1, site))
    standard.extend(state.site_ind(i) for i in range(site, site + sites))
    if site + sites < state.L:
        standard.append(state.bond(site + sites - 1, site + sites))
    if sites == 1:
        order = state[site].inds
    else:
        bond = state.bond(site, site + 1)
        order = tuple(ix for i in (site, site + 1) for ix in state[i].inds if ix != bond)
    shape = [state.ind_size(ix) for ix in standard]
    return local.reshape(shape).transpose([standard.index(ix) for ix in order]).ravel()


def _overlap_dmrg(
    operator,
    state,
    rank,
    cutoff,
    local_callback=None,
    maximum_local_actions=24,
    reference_state=None,
    local_sites=1,
    local_tolerance=1e-7,
):
    """One/two-site root following without DMRG-X H-squared environments."""
    from quimb.tensor.tn1d.dmrg import DMRG
    import quimb as qu

    overlap_cache = None if reference_state is None else _ReferenceOverlapCache(reference_state)

    class OverlapDMRG(DMRG):
        def _update_local_state(self, i, **options):
            import time

            start = time.monotonic()
            self._local_site = i
            pending = getattr(self, "_resume_local_record", None)
            if pending is not None:
                direction = options["direction"]
                if direction != pending.get("direction"):
                    raise ValueError("Local checkpoint sweep direction differs")
                completed = i <= pending["site"] if direction == "right" else i >= pending["site"]
                if completed:
                    # Rebuild only gauge and environments; do not repeat the
                    # eigenproblem at a site already present in the checkpoint.
                    self.ME_eff_ham.move_to(i)
                    if direction == "right":
                        self._k.left_canonize_site(i, bra=self._b)
                    else:
                        self._k.right_canonize_site(i + local_sites - 1, bra=self._b)
                    if overlap_cache is not None:
                        overlap_cache.prepare(self._k, direction)
                        overlap_cache.update(self._k, i, local_sites)
                    if i == (self.L - local_sites if direction == "right" else 0):
                        self._resume_local_record = None
                    value = pending.get("energy_cm", 0.0)
                    return value, value
                self._resume_local_record = None
            if overlap_cache is not None:
                overlap_cache.prepare(self._k, options["direction"])
            self._local_reference = (
                None
                if reference_state is None
                else _project_mps_reference(self._k, reference_state, i, local_sites, overlap_cache)
            )
            result = super()._update_local_state(i, **options)
            if overlap_cache is not None:
                overlap_cache.update(self._k, i, local_sites)
            if local_callback is not None:
                local_callback(
                    dict(
                        phase="complete",
                        site=i,
                        seconds=time.monotonic() - start,
                        dimension=getattr(self, "_local_dimension", None),
                        direction=options["direction"],
                        energy_cm=float(np.real(result[1])),
                        local_sites=local_sites,
                    ),
                    self.state,
                )
            return result

        def _eigs(self, A, B=None, v0=None):
            self._local_dimension = A.shape[0]
            if local_callback is not None:
                local_callback(
                    dict(
                        phase="begin",
                        site=getattr(self, "_local_site", None),
                        dimension=A.shape[0],
                        maximum_iterations=maximum_local_actions,
                        relative_tolerance=local_tolerance,
                    ),
                    None,
                )
            if B is not None:
                raise ValueError("Open-boundary orthonormal MPS required")
            energy, vector, local_info = _local_target_davidson(
                A,
                v0,
                maximum_actions=maximum_local_actions,
                relative_tolerance=local_tolerance,
                test_vector=getattr(self, "_local_reference", None),
            )
            if local_callback is not None:
                local_callback(
                    dict(
                        phase="local_solver",
                        site=getattr(self, "_local_site", None),
                        dimension=A.shape[0],
                        vector_actions=local_info["vector_actions"],
                        residual_norm=local_info["residual_norm"],
                        strategy=local_info["strategy"],
                    ),
                    None,
                )
            return np.asarray(energy), qu.qarray(vector[:, None])

    return OverlapDMRG(operator, p0=state, bond_dims=rank, cutoffs=cutoff, bsz=local_sites)


@_single_checkpoint_writer
def solve_vibrational_dmrg(
    operator,
    initial,
    *,
    settings=TensorTrainSettings(),
    excited=False,
    checkpoint=None,
    state_evaluator=None,
    local_callback=None,
    reference_state=None,
    state_id=None,
    local_sites=2,
):
    """Solve an open-boundary vibrational MPO with a rank-controlled MPS.

    Supply a reference MPS for a targeted excited state. An optional
    evaluator can verify the energy and residual against the original
    Hamiltonian rather than the compressed MPO. Pass a local, trusted
    checkpoint path to resume interrupted sweeps.
    """
    if local_sites not in (1, 2):
        raise ValueError("One- or two-site tensor updates required")
    qtn = _backend()
    signature = _operator_signature(operator)
    # quimb DMRG aligns the ket with the MPO upper legs; its local matrix
    # therefore uses the transpose of the public to_dense/apply convention.
    # Exchange physical legs once, preserving the original operator for
    # energies, residuals and checkpoint provenance (important for Fourier
    # bases with complex Hermitian mixed kinetic terms).
    dmrg_operator = operator.partial_transpose(range(operator.L))
    if any(np.iscomplexobj(t.data) for t in operator.tensors):
        signature = hashlib.sha256((signature + ":dmrg-ket-bra-v2").encode()).hexdigest()
    state = initial.copy()
    history = []
    dims = tuple(operator.phys_dim(i) for i in range(operator.L))
    if (
        initial.cyclic
        or operator.cyclic
        or initial.L != operator.L
        or tuple(initial.phys_dim(i) for i in range(initial.L)) != dims
    ):
        raise ValueError("Matching open-boundary modal bases are required")

    def ground_solver(current, rank):
        solver = qtn.DMRG2(dmrg_operator, p0=current, bond_dims=rank, cutoffs=settings.truncation_cutoff)
        solver.opts.update(
            local_eig_tol=settings.ground_local_tolerance, local_eig_maxiter=400,
            local_eig_ncv=settings.ground_local_krylov_dimension,
        )
        return solver

    compatible_signatures = {signature}
    if reference_state is not None:
        base_signature = signature
        if tuple(reference_state.phys_dim(i) for i in range(reference_state.L)) != tuple(
            operator.phys_dim(i) for i in range(operator.L)
        ):
            raise ValueError("Reference MPS dimensions differ")
        digest = hashlib.sha256((signature + repr((state_id, local_sites))).encode())
        for a in reference_state.arrays:
            digest.update(np.ascontiguousarray(a).tobytes())
        signature = digest.hexdigest()
        compatible_signatures = {signature}
        for previous_sites in (1, 2):
            previous = hashlib.sha256((base_signature + repr((state_id, previous_sites))).encode())
            for a in reference_state.arrays:
                previous.update(np.ascontiguousarray(a).tobytes())
            compatible_signatures.add(previous.hexdigest())
    path = None if checkpoint is None else Path(checkpoint)

    def measure_state(current):
        if state_evaluator is not None:
            return state_evaluator(current)
        norm = float(np.real(current.overlap(current)))
        if norm <= 0:
            raise ValueError("A nonzero DMRG state is required")
        image = operator.apply(current)
        energy = float(np.real(current.overlap(image)) / norm)
        residual = image.add_MPS(current * (-energy))
        # Canonicalization evaluates the norm without subtracting two
        # large nearly equal energy moments.
        residual.left_canonize()
        residual_norm = float(np.linalg.norm(residual[-1].data) / np.sqrt(norm))
        return dict(
            energy_cm=energy, residual_norm_cm=residual_norm, allowed_domain_probability=1.0
        )

    if path is not None and path.exists():
        with path.open("rb") as handle:
            saved = pickle.load(handle)
        if saved["operator_sha256"] not in compatible_signatures or saved["excited"] != excited:
            raise ValueError("Tensor checkpoint operator/root strategy mismatch")
        state = saved["state"]
        history = saved["history"]
        last = history[-1] if history else None
        if last is not None:
            evaluation = measure_state(state)
            for key in ("energy_cm", "residual_norm_cm", "allowed_domain_probability"):
                last[key] = float(evaluation[key])
            last["validation_scope"] = (
                "original operator callback" if state_evaluator is not None else "tensor residual"
            )
        qualified = bool(
            last is not None
            and last["energy_change_cm"] is not None
            and abs(last["energy_change_cm"]) <= settings.energy_tolerance_cm
            and last["residual_norm_cm"] <= settings.residual_tolerance_cm
            and abs(1.0 - last["allowed_domain_probability"]) <= 1e-9
        )
        if saved["converged"] and qualified:
            return saved
    completed = {r["maximum_bond"] for r in history}
    if history and not any(r not in completed for r in settings.bond_dimensions):
        completed.discard(max(settings.bond_dimensions))
    result = dict(
        state=state,
        history=history,
        converged=False,
        operator_sha256=signature,
        excited=excited,
        settings=settings,
        finite_domain_only=True,
    )
    local_path = (
        path.with_suffix(".local.pkl")
        if path is not None and settings.checkpoint_local_updates
        else None
    )

    def checkpoint_local(record, current_state):
        if current_state is not None and local_path is not None:
            temp = local_path.with_suffix(".tmp")
            with temp.open("wb") as f:
                pickle.dump(
                    dict(
                        state=current_state.copy(),
                        rank=rank,
                        completed_sweeps=completed_sweeps + len(solver.energies),
                        operator_sha256=signature,
                        excited=excited,
                        local_record=record,
                    ),
                    f,
                    pickle.HIGHEST_PROTOCOL,
                )
            temp.replace(local_path)
        if local_callback is not None:
            local_callback(dict(rank=rank, **record))

    for rank in settings.bond_dimensions:
        if rank in completed:
            continue
        final_rank = rank == settings.bond_dimensions[-1]
        local_tolerance = (
            settings.excited_local_tolerance
            if final_rank
            else max(1e-7, settings.excited_local_tolerance)
        )
        callback = (
            checkpoint_local if local_path is not None or local_callback is not None else None
        )

        def make_solver(current):
            if not excited:
                return ground_solver(current, rank)
            return _overlap_dmrg(
                dmrg_operator,
                current,
                rank,
                settings.truncation_cutoff,
                callback,
                reference_state=reference_state,
                local_sites=local_sites,
                local_tolerance=local_tolerance,
            )

        solver = make_solver(state)
        sweep_path = None if path is None else path.with_suffix(".sweep.pkl")
        completed_sweeps = 0
        if sweep_path is not None and sweep_path.exists():
            with sweep_path.open("rb") as handle:
                pending = pickle.load(handle)
            if (
                pending["operator_sha256"] not in compatible_signatures
                or pending["excited"] != excited
            ):
                raise ValueError("Sweep checkpoint operator/root strategy mismatch")
            if pending["rank"] == rank:
                state = pending["state"]
                completed_sweeps = pending["completed_sweeps"]
                solver = make_solver(state)
        if excited and local_path is not None and local_path.exists():
            with local_path.open("rb") as f:
                partial = pickle.load(f)
            if partial["operator_sha256"] not in compatible_signatures or not partial["excited"]:
                raise ValueError("Local tensor checkpoint mismatch")
            if partial["rank"] == rank and partial["completed_sweeps"] >= completed_sweeps:
                state = partial["state"]
                completed_sweeps = partial["completed_sweeps"]
                solver = make_solver(state)
                record = partial.get("local_record", {})
                if (
                    record.get("direction") in ("right", "left")
                    and record.get("local_sites") == local_sites
                ):
                    solver._resume_local_record = record
        original_post_sweep = solver._compute_post_sweep
        sweep_evaluation = [None]
        original_convergence = solver._check_convergence

        def checkpoint_sweep():
            original_post_sweep()
            if sweep_path is not None:
                sweep_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = sweep_path.with_suffix(".tmp")
                with temporary.open("wb") as handle:
                    pickle.dump(
                        dict(
                            state=solver.state.copy(),
                            rank=rank,
                            completed_sweeps=completed_sweeps + len(solver.energies),
                            operator_sha256=signature,
                            excited=excited,
                        ),
                        handle,
                        pickle.HIGHEST_PROTOCOL,
                    )
                temporary.replace(sweep_path)
            if local_path is not None and local_path.exists():
                local_path.unlink()
            sweep_evaluation[0] = measure_state(solver.state)

        def residual_convergence(unused_tolerance):
            if not original_convergence(settings.energy_tolerance_cm * 0.1):
                return False
            value = sweep_evaluation[0]
            return bool(
                value is not None
                and value["residual_norm_cm"] <= settings.residual_tolerance_cm
                and abs(1.0 - value["allowed_domain_probability"]) <= 1e-9
            )

        solver._compute_post_sweep = checkpoint_sweep
        solver._check_convergence = residual_convergence
        budget = settings.sweeps_per_rank
        if not final_rank and settings.warmup_sweeps is not None:
            budget = settings.warmup_sweeps
        remaining = budget - completed_sweeps
        if remaining > 0:
            # End a rank early only when both its energy and independent
            # original-domain residual qualify; otherwise use its sweep budget.
            solver.solve(
                tol=0.0,
                max_sweeps=remaining,
                verbosity=0,
                sweep_sequence=(
                    "R" if operator.L == 2 else ("RL" if completed_sweeps % 2 == 0 else "LR")
                ),
            )
        state = solver.state.copy()
        state.normalize()
        evaluation = measure_state(state)
        energy = float(evaluation["energy_cm"])
        residual = float(evaluation["residual_norm_cm"])
        allowed = float(evaluation["allowed_domain_probability"])
        if (
            not all(np.isfinite(x) for x in (energy, residual, allowed))
            or residual < 0
            or not -1e-10 <= allowed <= 1 + 1e-10
        ):
            raise ValueError("Invalid independent state evaluation")
        change = None if not history else energy - history[-1]["energy_cm"]
        record = dict(
            maximum_bond=rank,
            actual_maximum_bond=state.max_bond(),
            parameters=sum(a.size for a in state.arrays),
            energy_cm=energy,
            residual_norm_cm=residual,
            energy_change_cm=change,
            allowed_domain_probability=allowed,
            sweeps=completed_sweeps + len(solver.energies),
            validation_scope="original operator callback"
            if state_evaluator is not None
            else "tensor residual",
        )
        if reference_state is not None:
            norm = float(
                np.real(state.overlap(state)) * np.real(reference_state.overlap(reference_state))
            )
            record["initial_reference_overlap_squared"] = float(
                abs(state.overlap(reference_state)) ** 2 / norm
            )
            record["state_id"] = state_id
            record["local_sites"] = local_sites
        history.append(record)
        converged = bool(
            change is not None
            and abs(change) <= settings.energy_tolerance_cm
            and residual <= settings.residual_tolerance_cm
            and abs(1.0 - allowed) <= 1e-9
        )
        result = dict(
            state=state,
            history=history,
            converged=converged,
            operator_sha256=signature,
            excited=excited,
            excited_local_strategy="fixed global test-MPS maximum overlap; bounded local Davidson"
            if excited and reference_state is not None
            else "preceding local tensor maximum overlap; bounded local Davidson"
            if excited
            else None,
            settings=settings,
            finite_domain_only=True,
        )
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                pickle.dump(result, handle, pickle.HIGHEST_PROTOCOL)
            temporary.replace(path)
            path.with_suffix(".json").write_text(
                json.dumps(
                    {k: v for k, v in result.items() if k not in ("state", "settings")}, indent=2
                )
                + "\n"
            )
        if sweep_path is not None and sweep_path.exists():
            sweep_path.unlink()
        if converged:
            return result
    return result
