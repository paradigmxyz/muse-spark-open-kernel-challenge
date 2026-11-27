"""--eplb-algorithm need_aware: per-layer expert swaps on load and decode experts touched."""

import json
import os
import subprocess
import sys
import time
from multiprocessing import shared_memory

import numpy as np

TOPK, RANKS = 8, 8
MIN_GAIN = 0.02


def solve_layer(ids, rows, max_swaps, touch=None, decode_weight=0.0, min_gain=1e-4):
    """rows: physical slot -> logical expert (slot // 32 = rank); returns new rows."""
    rows = rows.astype(np.int64).copy()
    counts = np.bincount(ids.reshape(-1).astype(np.int64), minlength=256).astype(np.float64)
    per = len(rows) // RANKS
    mean = counts.sum() / RANKS
    tw = np.zeros(256) if touch is None or decode_weight <= 0 else touch / max(touch.sum() / RANKS, 1e-12)
    for _ in range(max_swaps):
        slots = rows.reshape(RANKS, per)
        load = counts[slots].sum(1) / mean
        tr = tw[slots].sum(1)
        best = load.max() + decode_weight * tr.max() - min_gain
        move = None
        for a in {int(load.argmax()), 0, int(tr.argmax())}:
            ea = slots[a]
            for b in range(RANKS):
                if b == a:
                    continue
                eb = slots[b]
                rest = [r for r in range(RANKS) if r not in (a, b)]
                d = (counts[eb][None, :] - counts[ea][:, None]) / mean
                dt = tw[eb][None, :] - tw[ea][:, None]
                j = np.maximum(np.maximum(load[a] + d, load[b] - d), load[rest].max()) + decode_weight * np.maximum(
                    np.maximum(tr[a] + dt, tr[b] - dt), tr[rest].max()
                )
                i, k = np.unravel_index(np.argmin(j), j.shape)
                if j[i, k] < best:
                    best, move = j[i, k], (a * per + i, b * per + k)
        if move is None:
            break
        p, q = move
        rows[p], rows[q] = rows[q], rows[p]
    return rows


def objective(ids, rows, touch=None, decode_weight=0.0):
    slots = rows.reshape(RANKS, -1)
    counts = np.bincount(ids.reshape(-1).astype(np.int64), minlength=256).astype(np.float64)
    j = (counts[slots].sum(1) / (counts.sum() / RANKS)).max()
    if touch is not None and decode_weight > 0:
        j += decode_weight * (touch[slots].sum(1) / max(touch.sum() / RANKS, 1e-12)).max()
    return j


def settle_layer(ids, rows, max_swaps, touch=None, decode_weight=0.0, min_gain=MIN_GAIN, block=512):
    """solve_layer on alternate blocks, kept only if the other blocks confirm the gain."""
    held = (np.arange(len(ids)) // block) % 2 == 1
    new = solve_layer(ids[~held], rows, max_swaps, touch, decode_weight)
    gain = objective(ids[held], rows, touch, decode_weight) - objective(ids[held], new, touch, decode_weight)
    return new if gain >= min_gain else rows.astype(np.int64)


def _views(buf, shape):
    """Shared block: ids [L, T, 8] int16, rows [L, 256] int64, touch [L, 256] float64."""
    off = -(-int(np.prod(shape)) * 2 // 8) * 8
    rows = np.ndarray((shape[0], 256), np.int64, buffer=buf, offset=off)
    touch = np.ndarray((shape[0], 256), np.float64, buffer=buf, offset=off + shape[0] * 256 * 8)
    return np.ndarray(shape, np.int16, buffer=buf), rows, touch


def _solve_one(args):
    from multiprocessing import resource_tracker

    job, layer = args
    shm = shared_memory.SharedMemory(name=job["shm"])
    resource_tracker.unregister(shm._name, "shared_memory")
    try:
        ids, rows, touch = _views(shm.buf, tuple(job["shape"]))
        rows[layer] = settle_layer(ids[layer], rows[layer], job["max_swaps"], touch[layer], job["decode_weight"])
    finally:
        del ids, rows, touch
        shm.close()


def _main():
    import multiprocessing as mp

    os.nice(19)
    job = json.loads(sys.argv[1])
    with mp.get_context("fork").Pool(job["workers"]) as pool:
        pool.map(_solve_one, [(job, i) for i in range(job["shape"][0])])


class NeedAwareSolver:
    """Rank 0, one solve at a time; poll() never blocks."""

    def __init__(self, max_swaps=16, workers=4, timeout_s=1200.0, decode_weight=0.0):
        self.job = dict(max_swaps=max_swaps, workers=workers, decode_weight=decode_weight)
        self.timeout_s = timeout_s
        self.proc = self.shm = None
        self.shape, self.started = None, 0.0

    @property
    def busy(self):
        return self.proc is not None

    def start(self, ids, rows, touch=None):
        """ids [L, T, 8] logical, rows [L, 256], touch [L, 256] or None."""
        nbytes = -(-ids.size * 2 // 8) * 8 + ids.shape[0] * 256 * 16
        if self.shm is None or self.shm.size < nbytes:
            self._close_shm()
            self.shm = shared_memory.SharedMemory(create=True, size=nbytes)
        self.shape = ids.shape
        sid, srows, stouch = _views(self.shm.buf, ids.shape)
        sid[:] = ids
        srows[:] = rows
        stouch[:] = 0 if touch is None else touch
        del sid, srows, stouch
        job = dict(self.job, shm=self.shm.name, shape=list(ids.shape))
        self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), json.dumps(job)],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.started = time.monotonic()

    def poll(self):
        if self.proc is None:
            return None
        if self.proc.poll() is None:
            if time.monotonic() - self.started > self.timeout_s:
                self.proc.kill()
                self.proc.wait()
                self.proc = None
            return None
        ok, self.proc = self.proc.returncode == 0, None
        if not ok:
            return None
        return _views(self.shm.buf, self.shape)[1].copy()

    def _close_shm(self):
        if self.shm is not None:
            self.shm.close()
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass
            self.shm = None

    def __del__(self):
        if self.proc is not None:
            self.proc.kill()
        self._close_shm()


if __name__ == "__main__":
    _main()
