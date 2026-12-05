"""Record every step of iterated subtraction for one pair of chains, for the PyMOL viewer.

The loop is the same as `fgsd.align._subtract` and uses the same primitives (`usalign`,
`coincide`, `kabsch`, `_keep_runs`); the difference is that each intermediate state is kept:

  pass k
    remaining residues of A and B before the pass
    US-align's alignment and superposition                     ("align")
    every refit of the superposition on coinciding pairs        ("refine")
    the final superposition, and for every aligned pair its CA distance, frame angle and
    verdict: ok / far (CA > tolerance) / turned (frame angle > tolerance) /
    short (coincides but in a run shorter than min_run)        ("refined")
    the accepted match, or why the loop stopped                 ("matched")

A test checks that the accepted matches are identical to `fgsd.align.local_matches`, so the
picture shown is the computation actually used.

Output folder:
    trace.json    everything above, positions are 0-based residue indices
    A.pdb, B.pdb  full-atom chains renumbered 1..L, so residue i of the trace is resi i+1

    micromamba run -n fgsd python -m fgsd.viz.trace 2SRC.A 1GRI.A --out traces/src_grb2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import gemmi
import numpy as np

from ..align import Params, _keep_runs, _rot_angle, coincide, kabsch, usalign
from ..structure import Chain, load_chain


def _verdicts(A: Chain, B: Chain, pairs: np.ndarray, R: np.ndarray, t: np.ndarray, p: Params):
    """CA distance, frame angle and verdict for each aligned pair (global positions)."""
    ia, ib = pairs[:, 0], pairs[:, 1]
    d = np.linalg.norm(A.ca[ia] @ R.T + t - B.ca[ib], axis=1)
    Fa, Fb = A.frames()[ia], B.frames()[ib]
    ang = _rot_angle(np.einsum("nji,jk,nkl->nil", Fb, R, Fa))
    ok = (d < p.ca_cut) & (ang < p.angle_cut)
    order = np.argsort(ia)
    kept = np.zeros(len(ia), bool)
    kept[order] = _keep_runs(ok[order], p.min_run)
    verdict = np.where(kept, "ok", np.where(ok, "short", np.where(d >= p.ca_cut, "far", "turned")))
    return [{"i": int(a), "j": int(b), "d": round(float(x), 3), "angle": round(float(y), 1), "verdict": str(v)}
            for a, b, x, y, v in zip(ia, ib, d, ang, verdict)]


def _rt(R, t) -> dict:
    return {"R": np.asarray(R).round(6).tolist(), "t": np.asarray(t).round(4).tolist()}


def trace_pair(A: Chain, B: Chain, p: Params = Params()) -> dict:
    """Run iterated subtraction on A and B, recording each pass. Returns a JSON-able dict."""
    remA, remB = np.arange(len(A)), np.arange(len(B))
    passes, stop = [], "reached max_iter"
    for k in range(1, p.max_iter + 1):
        rec = {"k": k, "remaining_a": remA.tolist(), "remaining_b": remB.tolist()}
        if len(remA) < p.min_match or len(remB) < p.min_match:
            stop = f"fewer than {p.min_match} residues left in a chain"
            break
        sa, sb = A.subset(remA), B.subset(remB)
        lpairs, R, t = usalign(sa, sb)
        gpairs = np.array([(remA[i], remB[j]) for i, j in lpairs]) if lpairs else np.zeros((0, 2), int)
        rec["align"] = {**_rt(R, t), "n_aligned": len(lpairs),
                        "pairs": _verdicts(A, B, gpairs, R, t, p) if len(gpairs) else []}
        if len(lpairs) < p.min_match:
            rec["accepted"], rec["stop"] = False, f"US-align aligned only {len(lpairs)} residues"
            passes.append(rec); stop = rec["stop"]
            break
        lp = np.array(lpairs)
        refine = []
        for _ in range(p.refine_iter):
            ok = coincide(sa, sb, lp, R, t, p)
            if ok.sum() < 3:
                break
            R, t = kabsch(sa.ca[lp[ok, 0]], sb.ca[lp[ok, 1]])
            refine.append({**_rt(R, t), "n_coincide_before": int(ok.sum())})
        rec["refine"] = refine
        final = _verdicts(A, B, gpairs, R, t, p)
        n_ok = sum(x["verdict"] == "ok" for x in final)
        rec["refined"] = {**_rt(R, t), "pairs": final,
                          "counts": {v: sum(x["verdict"] == v for x in final) for v in ("ok", "far", "turned", "short")}}
        if n_ok < p.min_match:
            rec["accepted"], rec["stop"] = False, f"only {n_ok} residues coincide (need {p.min_match})"
            passes.append(rec); stop = rec["stop"]
            break
        ka = np.array([x["i"] for x in final if x["verdict"] == "ok"])
        kb = np.array([x["j"] for x in final if x["verdict"] == "ok"])
        d = np.linalg.norm(A.ca[ka] @ R.T + t - B.ca[kb], axis=1)
        rec["accepted"] = True
        rec["match"] = {"idx_a": ka.tolist(), "idx_b": kb.tolist(), "n": int(len(ka)),
                        "rmsd": round(float(np.sqrt((d ** 2).mean())), 3), **_rt(R, t)}
        passes.append(rec)
        remA, remB = np.setdiff1d(remA, ka), np.setdiff1d(remB, kb)

    def info(c: Chain, tag: str) -> dict:
        return {"name": c.name, "file": f"{tag}.pdb", "n_res": len(c),
                "residues": [f"{r}{a}" for r, a in zip(c.resnames,
                             c.auth_ids if c.auth_ids is not None else c.seq_ids)],
                "ca": c.ca.round(3).tolist()}

    matched_a = sorted({i for x in passes if x.get("accepted") for i in x["match"]["idx_a"]})
    matched_b = sorted({j for x in passes if x.get("accepted") for j in x["match"]["idx_b"]})
    return {"version": 1, "A": info(A, "A"), "B": info(B, "B"),
            "params": {k: getattr(p, k) for k in ("ca_cut", "angle_cut", "min_run", "min_match", "max_iter", "refine_iter")},
            "passes": passes, "stop": stop,
            "a_only": sorted(set(range(len(A))) - set(matched_a)),
            "b_only": sorted(set(range(len(B))) - set(matched_b))}


def write_full_atom(c: Chain, path: Path, chain_id: str) -> None:
    """Full-atom PDB of exactly the residues in `c` (same order), renumbered 1..L, so PyMOL can
    draw cartoons and side chains while trace positions map to resi = position + 1."""
    st = gemmi.read_structure(str(c.meta["path"]))
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    by_label = {r.label_seq: r for r in st[0].get_subchain(c.meta["label_asym"]) if r.label_seq is not None}
    out = gemmi.Structure()
    out.cell, out.spacegroup_hm = st.cell, st.spacegroup_hm
    model = gemmi.Model("1")
    ch = gemmi.Chain(chain_id)
    for k, s in enumerate(c.seq_ids, start=1):
        res = by_label[int(s)].clone()
        res.seqid = gemmi.SeqId(k, " ")
        ch.add_residue(res)
    model.add_chain(ch)
    out.add_model(model)
    out.setup_entities()
    out.write_pdb(str(path))


def save(A: Chain, B: Chain, out: Path, p: Params = Params()) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tr = trace_pair(A, B, p)
    write_full_atom(A, out / "A.pdb", "A")
    write_full_atom(B, out / "B.pdb", "B")
    (out / "trace.json").write_text(json.dumps(tr))
    return tr


def load_spec(spec: str, by_label: bool = False) -> Chain:
    """'2SRC.A' → chain A of 2SRC (author chain id unless by_label), downloading if needed."""
    from ..rcsb import fetch_cif
    pdb, ch = spec.split(".")
    path = fetch_cif(pdb.upper())
    if by_label:
        return load_chain(path, ch, name=spec.upper())
    return load_chain(path, None, name=f"{pdb.upper()}.{ch}", auth_chain=ch)


def describe(tr: dict) -> str:
    lines = [f"{tr['A']['name']} ({tr['A']['n_res']} res) vs {tr['B']['name']} ({tr['B']['n_res']} res)"]
    for x in tr["passes"]:
        if x.get("accepted"):
            c = x["refined"]["counts"]
            lines.append(f"  pass {x['k']}: matched {x['match']['n']} residues, RMSD {x['match']['rmsd']} Å "
                         f"(aligned {x['align']['n_aligned']}: far {c['far']}, turned {c['turned']}, short-run {c['short']})")
        else:
            lines.append(f"  pass {x['k']}: stopped, {x.get('stop')}")
    lines.append(f"  stop: {tr['stop']}; A only {len(tr['a_only'])} residues, B only {len(tr['b_only'])}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Record iterated subtraction of two chains for the PyMOL viewer.")
    ap.add_argument("a", help="first chain as PDB.CHAIN, e.g. 2SRC.A (author chain id)")
    ap.add_argument("b", help="second chain, e.g. 1GRI.A")
    ap.add_argument("--out", default=None, help="output folder (default traces/<A>_<B>)")
    ap.add_argument("--label", action="store_true", help="chain ids are label_asym ids instead of author ids")
    ap.add_argument("--ca-cut", type=float, default=2.0)
    ap.add_argument("--angle-cut", type=float, default=45.0)
    ap.add_argument("--min-match", type=int, default=25)
    ap.add_argument("--min-run", type=int, default=4)
    ap.add_argument("--max-iter", type=int, default=6)
    a = ap.parse_args()
    A, B = load_spec(a.a, a.label), load_spec(a.b, a.label)
    p = Params(ca_cut=a.ca_cut, angle_cut=a.angle_cut, min_match=a.min_match, min_run=a.min_run, max_iter=a.max_iter)
    root = Path(__file__).resolve().parents[3]
    out = Path(a.out) if a.out else root / "traces" / f"{A.name}_{B.name}".replace(".", "")
    tr = save(A, B, out, p)
    print(describe(tr))
    print(f"wrote {out}  (in PyMOL: run pymol/fgsd_pymol.py, then fgsd_load {out})")


if __name__ == "__main__":
    main()
