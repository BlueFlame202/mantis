"""Foldseek prefilter: decide which chain pairs are worth subtracting.

Iterated subtraction costs ~0.3 CPU-s per pair, so all-vs-all is impossible beyond a few
thousand chains. Foldseek finds structurally similar pairs ~1000x faster; only its hits go
to US-align. Pairs are kept on alignment TM-score or aligned length, so partial matches
(one shared domain out of several) survive the filter.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .structure import Chain, write_pdb

FOLDSEEK = os.environ.get("FOLDSEEK") or shutil.which("foldseek") or "foldseek"


def write_pdbs(chains: list[Chain], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in chains:
        p = out_dir / f"{c.name}.pdb"
        if not p.exists():
            write_pdb(c, p)
    return out_dir


def search(pdb_dir: Path, work: Path, min_tm: float = 0.3, min_aln: int = 40,
           max_seqs: int = 2000, evalue: float = 1e-3, threads: int | None = None,
           exhaustive: bool = False) -> list[tuple[str, str, float, int]]:
    """All-vs-all Foldseek. Returns (query, target, alntmscore, alnlen) for kept pairs."""
    work.mkdir(parents=True, exist_ok=True)
    db, res, tsv = work / "db", work / "res", work / "hits.tsv"
    threads = threads or os.cpu_count() or 8
    run = lambda cmd: subprocess.run(cmd, check=True, capture_output=True, text=True)
    if not (work / "db.dbtype").exists():
        run([FOLDSEEK, "createdb", str(pdb_dir), str(db)])
    cmd = [FOLDSEEK, "search", str(db), str(db), str(res), str(work / "tmp"),
           "-a", "1", "--threads", str(threads), "-e", str(evalue),
           "--max-seqs", str(max_seqs), "--alignment-type", "2"]
    if exhaustive:
        cmd += ["--exhaustive-search", "1"]
    run(cmd)
    run([FOLDSEEK, "convertalis", str(db), str(db), str(res), str(tsv),
         "--format-output", "query,target,alntmscore,alnlen,qlen,tlen,evalue",
         "--threads", str(threads)])

    pairs, seen = [], set()
    with open(tsv) as fh:
        for line in fh:
            q, t, tm, aln, ql, tl, ev = line.rstrip("\n").split("\t")
            q, t = q.removesuffix(".pdb"), t.removesuffix(".pdb")
            if q == t:
                continue
            tm, aln = float(tm), int(aln)
            if tm < min_tm and aln < min_aln:
                continue
            key = (q, t) if q < t else (t, q)
            if key in seen:
                continue
            seen.add(key)
            pairs.append((key[0], key[1], tm, aln))
    return pairs


def prefilter(chains: list[Chain], work: Path, **kw) -> list[tuple[str, str, float, int]]:
    pdb_dir = write_pdbs(chains, work / "pdb")
    pairs = search(pdb_dir, work, **kw)
    n = len(chains)
    print(f"Foldseek: {len(pairs)} pairs kept out of {n*(n-1)//2} possible "
          f"({100*len(pairs)/max(n*(n-1)//2,1):.2f}%)", file=sys.stderr)
    return pairs
