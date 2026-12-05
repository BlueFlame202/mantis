"""Zero-temperature energy landscape of domain arrangements: is the second observed state a
minimum of a physical energy, or only of the data?

For each protein with two populated states (A, B from experiments.domain_dynamics, --pairs states):
  1. split the chain into two domains that each move rigidly from A to B (fgsd.dynamics.rigid_domains),
     plus free residues (hinges, floppy loops)
  2. describe the A → B domain motion as a screw (rotation about an axis plus a slide along it)
  3. on a grid of arrangements — fraction s of that screw (0 = A's arrangement, 1 = B's, outside
     [0, 1] = further along the same path) × a tilt φ about a perpendicular axis — hold the two
     domain cores at the target poses and let side chains, hinges and loops relax by energy
     minimisation in AMBER ff14SB with GBn2 implicit solvent at 0.15 M salt (fgsd.md)
  4. do the whole scan twice: once starting from A's atoms, once from B's. A's side chains are
     packed for A's arrangement and B's for B's, so each scan is biased towards its own start;
     a state that is a minimum in BOTH scans is supported by the energy, not by the packing.
The path is chosen using B, so this asks "is B a minimum along the A → B path", not "can B
be found blind"; the blind question is for dynamics.

    micromamba run -n fgsd python -m experiments.hinge_scan.run [--only P69441] [--workers 24]
"""
from __future__ import annotations

import json
import pickle
import sys
import time

import numpy as np

from fgsd.dynamics import rigid_domains, rotation, screw_params, screw_transform
from fgsd.md import backbone_atoms, match_residues, prepare_chain
from fgsd.structure import kabsch, process_pool

from ..domain_dynamics.run import ca_by_position, oracle_blocks
from ..paths import DATA, RESULTS

DD = RESULTS / "domain_dynamics" / "summary_states.json"
HINGE_CACHE = RESULTS / "hinges" / "cache"
CIF = DATA / "cif_hinges"
OUT = RESULTS / "hinge_scan"
S_GRID = np.round(np.arange(-0.5, 1.501, 0.1), 2)      # fraction of the A → B screw
S_GRID2 = np.round(np.arange(-0.4, 1.401, 0.2), 2)     # per-domain fractions when two domains move
PHI_GRID = np.arange(-20, 20.1, 10.0)                    # degrees of tilt about the perpendicular axis
CORE_CUT = 1.5            # Å: residues moved within this by their domain's rigid transform are core
N_DOMAINS = {"P69441": 3}                 # adenylate kinase: CORE + LID + NMP; others: 2
SKIP = {"P0DP23": "the calmodulin lobes change shape between the states (EF-hands open), so the change is not a rigid-domain motion"}
TOLERANCE = 10.0          # kJ/mol/nm, minimiser convergence
MAX_ITER = 2000
K_RESTRAINT = 5.0         # kcal/mol/Å² on core backbone N, CA, C


# --------------------------------------------------------------------------- geometry

def arrangement(p: dict, u: np.ndarray, s: float, phi: float) -> tuple[np.ndarray, np.ndarray]:
    """Pose of the moving domain at grid point (s, φ), relative to A's arrangement: the screw
    fraction s followed by a tilt φ about axis `u` through the screw axis point."""
    Rs, ts = screw_transform(p, s)
    Ru = rotation(u, phi)
    c = p["point"]
    return Ru @ Rs, Ru @ (ts - c) + c


def residue_labels(top, mapped: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Domain label (for moving, not restraining) of every topology residue: residues observed
    in both structures take their rigid-domain label, free ones (−1) and residues present in
    only one structure (rebuilt loops, extra termini) take the nearest labelled residue's."""
    n = top.getNumResidues()
    out = np.full(n, -1)
    near = labels.copy()
    lab_idx = np.flatnonzero(labels >= 0)
    for i in np.flatnonzero(labels < 0):
        near[i] = labels[lab_idx[np.argmin(np.abs(lab_idx - i))]]
    for i, r in enumerate(mapped):
        if r >= 0:
            out[r] = near[i]
    known = np.flatnonzero(out >= 0)
    for r in np.flatnonzero(out < 0):
        out[r] = out[known[np.argmin(np.abs(known - r))]]
    return out


# --------------------------------------------------------------------------- worker

_CACHE: dict = {}


def _minimise(job: dict) -> dict:
    from fgsd.md import RestrainedMinimizer
    key = job["key"]
    if key not in _CACHE:
        _CACHE.clear()
        payload = pickle.loads(job["payload"])
        payload["min"] = RestrainedMinimizer(payload["top"], payload["restrained"], k=K_RESTRAINT)
        _CACHE[key] = payload
    P = _CACHE[key]
    pos = P["pos"].copy()
    for mv, (R, t) in zip(P["moving_atoms"], job["moves"]):
        pos[mv] = pos[mv] @ R.T + t
    tgt = pos[P["restrained"]]
    t0 = time.time()
    r = P["min"].minimise(pos, tgt, tolerance=TOLERANCE, max_iterations=MAX_ITER)
    dev = np.sqrt(((r["positions"][P["restrained"]] - tgt) ** 2).sum(1).mean())
    return {"x": job["x"], "y": job["y"], "start": job["start"], "seconds": time.time() - t0,
            "restraint_rmsd": float(dev), **{k: v for k, v in r.items() if k != "positions"}}


# --------------------------------------------------------------------------- per protein

def setup(acc: str, e: dict) -> dict:
    """Domains, screw paths and prepared all-atom chains (from A and from B) for one protein.

    The largest rigid domain is held fixed. With one moving domain the grid is (screw fraction
    s, tilt φ); with two (adenylate kinase) it is (s of the first, s of the second)."""
    data = pickle.loads((HINGE_CACHE / f"{acc}.pkl").read_bytes())
    byname = {s["name"]: s for s in data["structures"]}
    SA, SB = byname[e["A"]], byname[e["B"]]
    ma, mb = ca_by_position(SA), ca_by_position(SB)
    positions = np.array(sorted(p for p in ma if p in mb))
    a = np.array([ma[p] for p in positions]); b = np.array([mb[p] for p in positions])
    nd = N_DOMAINS.get(acc, 2)
    labels = rigid_domains(a, b, oracle_blocks(a, b, nd), core_cut=CORE_CUT)
    order = sorted((k for k in range(nd) if (labels == k).sum() >= 4), key=lambda k: -(labels == k).sum())
    fixed, moving = order[0], order[1:]
    Rf, tf = kabsch(b[labels == fixed], a[labels == fixed])
    bA = b @ Rf.T + tf
    screws, doms = [], []
    for k in moving:
        m = labels == k
        Rm, tm = kabsch(a[m], bA[m])
        p = screw_params(Rm, tm)
        cm = a[m].mean(0)
        u = np.cross(p["axis"], cm - p["point"]); u /= np.linalg.norm(u)
        fit = float(np.sqrt(((a[m] @ Rm.T + tm - bA[m]) ** 2).sum(1).mean()))
        screws.append((p, u))
        doms.append({"residues": int(m.sum()), "ranges": _ranges(positions[m] + 1), "angle": p["angle"],
                     "slide": p["slide"], "core_fit_rmsd": fit})
    if len(moving) == 1:
        axes = {"x": "fraction of the A→B screw, s", "y": "tilt about the perpendicular axis, φ (°)"}
        xs, ys = S_GRID, PHI_GRID
    else:
        axes = {"x": f"fraction of the A→B screw of moving domain 1 ({doms[0]['angle']:.0f}°)",
                "y": f"fraction of the A→B screw of moving domain 2 ({doms[1]['angle']:.0f}°)"}
        xs, ys = S_GRID2, S_GRID2
    # relabel: 0 fixed, 1.. moving (in order), -1 free
    rel = np.full(len(labels), -1)
    rel[labels == fixed] = 0
    for j, k in enumerate(moving):
        rel[labels == k] = j + 1
    starts = {}
    for name, S, xyz, s0, frame in (("A", SA, a, 0.0, (np.eye(3), np.zeros(3))), ("B", SB, b, 1.0, (Rf, tf))):
        ca_full = S["ca"][S["pos"] >= 0]
        top, pos = prepare_chain(CIF / f"{S['pdb']}.cif.gz", ca_full, trim_to=xyz)
        mapped = match_residues(top, pos, xyz)
        pos = pos @ frame[0].T + frame[1]                    # into A's frame (fixed domains overlaid)
        rl = residue_labels(top, mapped, rel)
        core = mapped[(rel >= 0) & (mapped >= 0)]
        restrained = backbone_atoms(top, core)
        moving_atoms = [np.array([at.index for at in top.atoms() if rl[at.residue.index] == j + 1], int)
                        for j in range(len(moving))]
        starts[name] = {"s0": s0,
                        "payload": pickle.dumps({"top": top, "pos": pos, "restrained": restrained,
                                                 "moving_atoms": moving_atoms}),
                        "n_atoms": top.getNumAtoms()}
    info = {"name": e["name"], "A": e["A"], "B": e["B"], "n_residues": len(positions),
            "fixed_domain": {"residues": int((rel == 0).sum()), "ranges": _ranges(positions[rel == 0] + 1)},
            "moving_domains": doms, "free_residues": int((rel < 0).sum()),
            "free_ranges": _ranges(positions[rel < 0] + 1), "axes": axes,
            "atoms": {k: v["n_atoms"] for k, v in starts.items()}}
    return {"info": info, "screws": screws, "starts": starts, "xs": xs, "ys": ys}


def moves_for(screws: list, x: float, y: float, s0: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rigid moves taking each moving domain from a start's own arrangement (screw fraction s0,
    0 for A and 1 for B) to grid point (x, y)."""
    if len(screws) == 1:
        targets = [(x, y)]                               # (s, φ)
    else:
        targets = [(x, 0.0), (y, 0.0)]                   # (s1, 0), (s2, 0)
    out = []
    for (p, u), (s, phi) in zip(screws, targets):
        R, t = arrangement(p, u, s, phi)
        R0, t0 = arrangement(p, u, s0, 0.0)
        Ri, ti = R0.T, -R0.T @ t0
        out.append((R @ Ri, R @ ti + t))
    return out


def _ranges(nums: np.ndarray) -> list[list[int]]:
    out = []
    for n in map(int, nums):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="UniProt accessions to run (default: all)")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    dd = json.loads(DD.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    with process_pool(args.workers) as pool:
        for acc, e in dd["proteins"].items():
            if args.only and acc not in args.only:
                continue
            if acc in SKIP:
                print(f"{e['name']}: skipped, {SKIP[acc]}", file=sys.stderr)
                continue
            t0 = time.time()
            S = setup(acc, e)
            print(f"{e['name']}: fixed {S['info']['fixed_domain']['residues']}, moving "
                  f"{[(d['residues'], round(d['angle'])) for d in S['info']['moving_domains']]}, free {S['info']['free_residues']}, "
                  f"atoms {S['info']['atoms']} (setup {time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
            jobs = []
            for start, st in S["starts"].items():
                for x in S["xs"]:
                    for y in S["ys"]:
                        jobs.append({"key": f"{acc}:{start}", "payload": st["payload"], "start": start,
                                     "x": float(x), "y": float(y), "moves": moves_for(S["screws"], float(x), float(y), st["s0"])})
            res = list(pool.map(_minimise, jobs, chunksize=4))
            out = {**S["info"], "x_grid": list(map(float, S["xs"])), "y_grid": list(map(float, S["ys"])), "points": res}
            (OUT / f"{acc}.json").write_text(json.dumps(out, indent=1, default=float))
            y0 = 0.0 if len(S["screws"]) == 1 else None
            for start in ("A", "B"):
                pts = [r for r in res if r["start"] == start and (r["y"] == y0 if y0 is not None else r["x"] == r["y"])]
                e0 = min(r["salt_total"] for r in pts)
                prof = " ".join(f"{r['salt_total'] - e0:5.0f}" for r in pts)
                print(f"   from {start}, {'φ=0' if y0 is not None else 'diagonal'}, ΔE by x: {prof}", file=sys.stderr, flush=True)
            print(f"   done in {time.time() - t0:.0f} s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
