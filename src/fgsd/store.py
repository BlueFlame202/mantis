"""Parse structures once into a compact cache of Chains (backbone, numbering, binding mask).

Parsing mmCIF dominates repeated runs, and ligand-binding residues need the full structure,
so both are done once, in parallel, and saved as pickled shards of Chains. Later runs load the
shards in seconds and never touch the structure files again.

A *record* describes one chain to load: {"pdb", "asym" (label chain id), "auth_asym"
(author chain id)}, optionally "cath" and "description", which are copied into chain.meta.
Shards are cached by position (shard_0000.pkl = the first `shard` keys), so use a new
out_dir whenever the key list changes.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

from .annotate import binding_mask
from .structure import Chain, load_chain, process_pool


def parse_record(args) -> tuple[str, Chain | None, str | None]:
    """Worker: load one chain by author id, drop it if shorter than min_len, compute its
    binding mask. Returns (key, chain or None, error or None) so one bad file never stops a run."""
    key, rec, cif_dir, min_len = args
    path = Path(cif_dir) / f"{rec['pdb']}.cif.gz"
    try:
        c = load_chain(path, rec["asym"], name=key, auth_chain=rec["auth_asym"])
    except Exception as e:
        return key, None, f"parse: {e}"
    if len(c) < min_len:
        return key, None, "too_short"
    try:
        bind, ligs = binding_mask(c)
    except Exception:
        bind, ligs = None, []
    c.meta.update(pdb=rec["pdb"], cath=rec.get("cath", []), description=rec.get("description"),
                  binding=bind, ligands=ligs)
    return key, c, None


def build_store(records: dict, keys: list[str], out_dir: Path, cif_dir: Path, shard: int = 1000,
                workers: int | None = None, min_len: int = 40) -> list[Chain]:
    """Parse the chains named by `keys` into shards in out_dir (shards already there are
    loaded instead) and return all chains."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chains, errors = [], {}
    for k0 in range(0, len(keys), shard):
        f = out_dir / f"shard_{k0 // shard:04d}.pkl"
        if f.exists():
            chains += pickle.loads(f.read_bytes())
            continue
        part = []
        with process_pool(workers) as ex:
            jobs = [(k, records[k], str(cif_dir), min_len) for k in keys[k0:k0 + shard]]
            for key, c, err in ex.map(parse_record, jobs, chunksize=8):
                if c is None:
                    errors[key] = err
                else:
                    part.append(c)
        f.write_bytes(pickle.dumps(part))
        chains += part
        print(f"\r  store {min(k0 + shard, len(keys))}/{len(keys)} ({len(errors)} skipped)", end="", file=sys.stderr)
    print(file=sys.stderr)
    return chains


def load_store(out_dir: Path) -> list[Chain]:
    """Load every shard in a store folder."""
    chains = []
    for f in sorted(Path(out_dir).glob("shard_*.pkl")):
        chains += pickle.loads(f.read_bytes())
    return chains
