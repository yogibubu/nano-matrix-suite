"""MPI condition scheduling around the same shared request and checkpoint core.

Ranks own complete T,p solves, preserving all E,J couplings. Local process and
BLAS budgets are divided between ranks on each host; no replicated full-grid
numerics or result averaging occurs. mpi4py is optional outside MPI entry.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import socket
from .workflow import run_request


def _identity():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    digest.update((Path(__file__).parent.parent / "rates.py").read_bytes())
    return digest.hexdigest()


def run_distributed_request(request, communicator):
    """Return deterministic complete output on rank zero, None elsewhere.

    The caller supplies an MPI-compatible communicator. Failed conditions are
    gathered before errors are raised on every rank, avoiding a blocked root
    gather. A killed process remains the launcher's responsibility; completed
    condition checkpoints survive and can be resumed with another rank count.
    """
    rank = communicator.Get_rank()
    size = communicator.Get_size()
    identity = json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False)
    records = communicator.allgather(
        dict(
            host=socket.gethostname(),
            input_sha256=hashlib.sha256(identity.encode()).hexdigest(),
            source_sha256=_identity(),
        )
    )
    if len({(r["input_sha256"], r["source_sha256"]) for r in records}) != 1:
        raise ValueError("distributed ranks must use identical inputs and source code")
    local_ranks = sum(r["host"] == records[rank]["host"] for r in records)
    available = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    )
    settings = request.get("execution", {})
    host_budget = settings.get("cpu_budget", available)
    outcomes = []
    try:
        if (
            isinstance(host_budget, bool)
            or not isinstance(host_budget, int)
            or not 1 <= host_budget <= available
        ):
            raise ValueError("per-host CPU budget exceeds available CPUs")
        rank_budget = host_budget // local_ranks
        threads = settings.get("threads_per_worker", 1)
        if (
            rank_budget < 1
            or isinstance(threads, bool)
            or not isinstance(threads, int)
            or not 1 <= threads <= rank_budget
        ):
            raise ValueError("MPI ranks and numerical threads exceed the per-host CPU budget")
        pressures = request["pressures_Pa"]
        temperatures = request["temperatures_K"]
        by_temperature = {}
        for index in range(rank, len(temperatures) * len(pressures), size):
            ti, pi = divmod(index, len(pressures))
            by_temperature.setdefault(ti, []).append(pi)
        for ti, pressure_indices in by_temperature.items():
            part = copy.deepcopy(request)
            part["temperatures_K"] = [temperatures[ti]]
            part["pressures_Pa"] = [pressures[pi] for pi in pressure_indices]
            if "capture" in part:
                part["capture"]["reactant_log_partition_per_cm3"] = [
                    request["capture"]["reactant_log_partition_per_cm3"][ti]
                ]
            part["execution"] = dict(
                settings, cpu_budget=rank_budget, workers=1, threads_per_worker=threads
            )
            result = run_request(part)
            metadata = {k: v for k, v in result.items() if k not in {"rows", "execution"}}
            outcomes.extend(
                dict(
                    index=ti * len(pressures) + pi,
                    row=row,
                    metadata=metadata,
                )
                for pi, row in zip(pressure_indices, result["rows"], strict=True)
            )
        payload = dict(rows=outcomes, error=None)
    except Exception as exc:
        payload = dict(rows=outcomes, error=f"{type(exc).__name__}: {exc}")
    gathered = communicator.gather(payload, root=0)
    error = None
    result = None
    if rank == 0:
        failures = [
            f"rank {i}: {part['error']}" for i, part in enumerate(gathered) if part["error"]
        ]
        if failures:
            error = "distributed condition failure; completed checkpoints retained: " + "; ".join(
                failures
            )
        else:
            rows = [row for part in gathered for row in part["rows"]]
            rows.sort(key=lambda row: row["index"])
            expected = len(request["temperatures_K"]) * len(request["pressures_Pa"])
            if [row["index"] for row in rows] != list(range(expected)) or not rows:
                error = "distributed rows are missing, duplicated or the request grid is empty"
            else:
                result = dict(
                    rows[0]["metadata"],
                    rows=[row["row"] for row in rows],
                    execution=dict(
                        distributed=True,
                        ranks=size,
                        hosts=[r["host"] for r in records],
                        threads_per_rank=threads,
                        cpu_budget_per_host=host_budget,
                        source_sha256=records[0]["source_sha256"],
                    ),
                )
    error = communicator.bcast(error, root=0)
    if error:
        raise RuntimeError(error)
    return result


def run_mpi_file(input_path, output_path):
    from mpi4py import MPI
    from matrix_core.atomic_io import atomic_json_write

    communicator = MPI.COMM_WORLD
    rank = communicator.Get_rank()
    record = None
    if rank == 0:
        try:
            data = Path(input_path).read_bytes()
            record = dict(
                request=json.loads(data), sha256=hashlib.sha256(data).hexdigest(), error=None
            )
        except Exception as exc:
            record = dict(error=f"{type(exc).__name__}: {exc}")
    record = communicator.bcast(record, root=0)
    if record["error"]:
        raise ValueError(record["error"])
    result = run_distributed_request(record["request"], communicator)
    error = None
    if rank == 0:
        try:
            result["input_sha256"] = record["sha256"]
            atomic_json_write(output_path, result, allow_nan=False)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    error = communicator.bcast(error, root=0)
    if error:
        raise OSError(error)
    return result
