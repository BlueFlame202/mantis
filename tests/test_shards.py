"""Sharded subtraction: Parquet round-trip and resume."""
import numpy as np

from fgsd.align import Params, all_pairs
from fgsd.rcsb import CIF_DIR, fetch_cif
from fgsd.shards import read_shards, run_sharded
from fgsd.structure import load_chain


def _chains():
    out = []
    for pdb, ch in (("1SHF", "A"), ("1SHA", "A"), ("2SRC", "A"), ("1GRI", "A")):
        fetch_cif(pdb)
        out.append(load_chain(CIF_DIR / f"{pdb}.cif", ch, name=f"{pdb}.{ch}"))
    return out


def test_parquet_roundtrip_and_resume(tmp_path):
    chains = _chains()
    pairs = [(a.name, b.name) for i, a in enumerate(chains) for b in chains[i + 1:]]
    direct = all_pairs(chains, Params(), workers=2, pairs=pairs)
    got = run_sharded(chains, pairs, tmp_path, shard=2, workers=2)
    assert len(got) == len(direct)
    key = lambda m: (m.a, m.b, tuple(m.idx_a[:3]))
    for x, y in zip(sorted(direct, key=key), sorted(got, key=key)):
        assert (x.a, x.b) == (y.a, y.b)
        assert np.array_equal(x.idx_a, y.idx_a) and np.array_equal(x.idx_b, y.idx_b)
        assert np.allclose(x.R, y.R, atol=1e-5) and abs(x.rmsd - y.rmsd) < 1e-6
    shards = sorted(tmp_path.glob("shard_*.parquet"))
    assert len(shards) == 3
    # resume: delete one shard, rerun, only that one is recomputed and the result is identical
    mtimes = {f: f.stat().st_mtime for f in shards}
    shards[1].unlink()
    again = run_sharded(chains, pairs, tmp_path, shard=2, workers=2)
    assert len(again) == len(got)
    assert shards[0].stat().st_mtime == mtimes[shards[0]]
    assert len(read_shards(tmp_path)) == len(got)
