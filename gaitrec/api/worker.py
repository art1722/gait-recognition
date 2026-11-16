"""One process per model: the official GaitGraph and GaitGraph2 sources both define `models`."""

from __future__ import annotations

import multiprocessing as mp
import threading
import traceback
from typing import Sequence

import numpy as np


def _serve(conn, approach: str, spec: dict, device: str, threads: int) -> None:
    try:
        import torch

        torch.set_num_threads(threads)
        from .backends import BACKENDS

        backend = BACKENDS[approach](spec, device)
        conn.send(("ready", backend.info))
    except Exception as exc:
        conn.send(("error", f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"))
        return
    while True:
        try:
            message = conn.recv()
        except EOFError:
            return
        if message is None:
            return
        try:
            conn.send(("ok", backend.embed(message)))
        except Exception as exc:
            conn.send(("error", f"{type(exc).__name__}: {exc}"))


class WorkerError(RuntimeError):
    pass


class ModelWorker:
    def __init__(self, spec, device: str, threads: int):
        context = mp.get_context("spawn")
        self._conn, child = context.Pipe()
        self._process = context.Process(target=_serve, daemon=True,
                                        args=(child, spec.approach, spec.worker_args(), device, threads))
        self._lock = threading.Lock()
        self._process.start()
        child.close()

    def wait_ready(self) -> dict:
        try:
            status, payload = self._conn.recv()
        except EOFError as exc:
            raise WorkerError("Model worker exited during startup; see the server log") from exc
        if status != "ready":
            raise WorkerError(payload)
        return payload

    def embed(self, skeletons: Sequence[np.ndarray]) -> np.ndarray:
        with self._lock:
            if not self._process.is_alive():
                raise WorkerError("Model worker is not running")
            self._conn.send(list(skeletons))
            try:
                status, payload = self._conn.recv()
            except EOFError as exc:
                raise WorkerError("Model worker exited; see the server log") from exc
        if status != "ok":
            raise WorkerError(payload)
        return np.asarray(payload, dtype=np.float32)

    def close(self) -> None:
        try:
            with self._lock:
                self._conn.send(None)
        except (BrokenPipeError, OSError):
            pass
        self._process.join(timeout=10)
        if self._process.is_alive():
            self._process.terminate()
