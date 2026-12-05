"""Sharded, resumable iterated subtraction for large pair lists.

Each shard of pairs is written to its own Parquet file (as .tmp, then renamed, so a shard is
either complete or absent), and an interrupted run restarts at the first missing shard.
Shards are identified by position in the pair list: use a new folder when the list changes.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .align import Match, Params, all_pairs
from .structure import Chain


def _to_table(ms: list[Match]) -> pa.Table:
    return pa.table({
        "a": [m.a for m in ms], "b": [m.b for m in ms],
        "idx_a": [m.idx_a.astype(np.int32) for m in ms], "idx_b": [m.idx_b.astype(np.int32) for m in ms],
        "R": [m.R.ravel().astype(np.float32) for m in ms], "t": [m.t.astype(np.float32) for m in ms],
        "rmsd": [float(m.rmsd) for m in ms], "level": [int(m.level) for m in ms]})


def read_shards(out_dir: Path) -> list[Match]:
    ms = []
    for f in sorted(out_dir.glob("shard_*.parquet")):
        t = pq.read_table(f).to_pydict()
        for i in range(len(t["a"])):
            ms.append(Match(t["a"][i], t["b"][i], np.asarray(t["idx_a"][i], dtype=np.int64),
                            np.asarray(t["idx_b"][i], dtype=np.int64),
                            np.asarray(t["R"][i], dtype=float).reshape(3, 3), np.asarray(t["t"][i], dtype=float),
                            t["rmsd"][i], t["level"][i]))
    return ms


def run_sharded(chains: list[Chain], pairs: list[tuple[str, str]], out_dir: Path, p: Params = Params(),
        shard: int = 20000, workers: int | None = None) -> list[Match]:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_sh = (len(pairs) + shard - 1) // shard
    t0 = time.time()
    for k in range(n_sh):
        f = out_dir / f"shard_{k:05d}.parquet"
        if f.exists():
            continue
        ms = all_pairs(chains, p, workers=workers, pairs=pairs[k * shard:(k + 1) * shard])
        tmp = f.with_suffix(".tmp")
        pq.write_table(_to_table(ms), tmp)
        tmp.rename(f)                                   # atomic: a shard is either complete or absent
        done = min((k + 1) * shard, len(pairs))
        rate = done / max(time.time() - t0, 1e-9)
        print(f"  subtraction shard {k + 1}/{n_sh}: {done}/{len(pairs)} pairs, {rate:.0f} pairs/s", file=sys.stderr)
    return read_shards(out_dir)
