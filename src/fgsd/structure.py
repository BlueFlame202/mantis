"""Residue-level protein chain representation.

A chain is an ordered list of residue "states": (residue type, backbone frame).
The backbone frame of residue i is the orthonormal frame built from its N, CA, C atoms,
so two residues can be compared both by position (CA) and by orientation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np

@dataclass
class Chain:
    name: str
    resnames: list[str]
    seq_ids: np.ndarray          # label_seq_id (matches RCSB/CATH annotations)
    n: np.ndarray                # (L, 3)
    ca: np.ndarray               # (L, 3)
    c: np.ndarray                # (L, 3)
    meta: dict = field(default_factory=dict)
    auth_ids: np.ndarray | None = None   # author residue numbers (M-CSA / literature numbering)

    def __len__(self) -> int:
        return len(self.resnames)

    def subset(self, idx: np.ndarray, name: str | None = None) -> "Chain":
        idx = np.asarray(idx, dtype=int)
        return Chain(name or self.name, [self.resnames[i] for i in idx], self.seq_ids[idx],
                     self.n[idx], self.ca[idx], self.c[idx], dict(self.meta),
                     None if self.auth_ids is None else self.auth_ids[idx])

    def transformed(self, R: np.ndarray, t: np.ndarray, name: str | None = None) -> "Chain":
        f = lambda x: x @ R.T + t
        return Chain(name or self.name, list(self.resnames), self.seq_ids.copy(),
                     f(self.n), f(self.ca), f(self.c), dict(self.meta),
                     None if self.auth_ids is None else self.auth_ids.copy())

    def frames(self) -> np.ndarray:
        """(L, 3, 3) rotation matrices; columns are the local frame axes."""
        e1 = self.c - self.ca
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        v = self.n - self.ca
        e2 = v - (v * e1).sum(1, keepdims=True) * e1
        e2 /= np.linalg.norm(e2, axis=1, keepdims=True)
        e3 = np.cross(e1, e2)
        return np.stack([e1, e2, e3], axis=2)

def concat(chains: list[Chain], name: str) -> Chain:
    """Concatenate chains into one (renumbering seq_ids 1..L)."""
    L = sum(len(c) for c in chains)
    return Chain(name, sum((c.resnames for c in chains), []), np.arange(1, L + 1),
                 np.vstack([c.n for c in chains]), np.vstack([c.ca for c in chains]),
                 np.vstack([c.c for c in chains]))

def load_chain(path: str | Path, label_asym: str, name: str | None = None,
               auth_chain: str | None = None) -> Chain:
    """Load one polymer chain from an mmCIF file, first model.

    By default `label_asym` selects the subchain by label_asym_id (what CATH/ECOD
    annotations use). Pass `auth_chain` instead to select by author chain id (what M-CSA
    and the literature use); the first polymer subchain of that chain is taken.
    """
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    model = st[0]
    if auth_chain is not None:
        ch = model.find_chain(auth_chain)
        if ch is None:
            raise ValueError(f"no author chain {auth_chain} in {path}")
        subs = [s for s in ch.subchains() if s.check_polymer_type() in
                (gemmi.PolymerType.PeptideL, gemmi.PolymerType.PeptideD)]
        if not subs:
            raise ValueError(f"no polymer subchain in author chain {auth_chain} of {path}")
        residues = list(subs[0])
        label_asym = subs[0][0].subchain
    else:
        residues = list(model.get_subchain(label_asym))
    names, seq, auth, N, CA, C = [], [], [], [], [], []
    for res in residues:
        info = gemmi.find_tabulated_residue(res.name)
        if info is None or not info.is_amino_acid():
            continue
        atoms = {}
        for a in res:
            if a.name in ("N", "CA", "C") and a.name not in atoms:
                atoms[a.name] = a.pos
        if len(atoms) < 3 or res.label_seq is None:
            continue
        names.append(res.name)
        seq.append(res.label_seq)
        auth.append(res.seqid.num)
        N.append(atoms["N"].tolist()); CA.append(atoms["CA"].tolist()); C.append(atoms["C"].tolist())
    if not names:
        raise ValueError(f"no residues for {path}:{label_asym}")
    meta = {"path": str(path), "label_asym": label_asym}
    if auth_chain is not None:
        meta["auth_chain"] = auth_chain
    return Chain(name or f"{Path(path).stem.upper()}.{label_asym}", names, np.array(seq),
                 np.array(N), np.array(CA), np.array(C), meta, np.array(auth))

def write_pdb(chain: Chain, path: str | Path, residue_numbers: np.ndarray | None = None) -> None:
    """Write backbone-only PDB. Residues are numbered 1..L unless given."""
    nums = np.arange(1, len(chain) + 1) if residue_numbers is None else residue_numbers
    lines, k = [], 1
    for i, rn in enumerate(chain.resnames):
        for an, xyz, el in (("N", chain.n[i], "N"), ("CA", chain.ca[i], "C"), ("C", chain.c[i], "C")):
            lines.append(f"ATOM  {k:5d}  {an:<3s} {rn:>3s} A{int(nums[i]) % 10000:4d}    "
                         f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {el:>2s}")
            k += 1
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n")

def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimizing |R P + t - Q|."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc

def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])

def ss_class(chain: Chain, start: int, end: int) -> str:
    """Coarse secondary structure of a segment from CA(i, i+3) distances: ~5 Å in a helix,
    ~10 Å in a strand. Returns 'helix', 'strand' or 'mixed' (or '?' if shorter than 4)."""
    ca = chain.ca[start:end]
    if len(ca) < 4:
        return "?"
    d = np.linalg.norm(ca[3:] - ca[:-3], axis=1)
    if (d < 6.0).mean() > 0.8:
        return "helix"
    if (d > 9.0).mean() > 0.8:
        return "strand"
    return "mixed"

def process_pool(workers: int | None = None):
    """Process pool using the forkserver start method.

    pyarrow (and some BLAS builds) start threads in the parent; forking a multi-threaded
    process can deadlock the child, which on a day-long run is a real risk. forkserver
    forks workers from a clean single-threaded server instead.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"))


def _dihedral(p0, p1, p2, p3) -> np.ndarray:
    """Dihedral angles (degrees, -180..180) for arrays of 4-point sets, each of shape (n, 3)."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - (b0 * b1n).sum(1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(1, keepdims=True) * b1n
    x = (v * w).sum(1)
    y = (np.cross(b1n, v) * w).sum(1)
    return np.degrees(np.arctan2(y, x))


def _angle(a, b, c) -> np.ndarray:
    """Angle a-b-c in degrees for arrays of points, each of shape (n, 3)."""
    u, v = a - b, c - b
    cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def backbone_geometry(chain: Chain, max_peptide: float = 2.0) -> dict[str, np.ndarray]:
    """Per-residue backbone geometry, NaN where undefined (chain ends, chain breaks).

    tau       bond angle N-CA-C (restrained near 111° by chemistry and by refinement)
    phi, psi  backbone dihedrals C(i-1)-N-CA-C and N-CA-C-N(i+1)
    ca_angle  CA pseudo-angle CA(i-1)-CA(i)-CA(i+1)
    ca_dihedral  CA pseudo-dihedral CA(i-1)-CA(i)-CA(i+1)-CA(i+2)

    A peptide bond C(i)-N(i+1) longer than `max_peptide` Å counts as a break (missing residues),
    so no angle spans it."""
    L = len(chain)
    out = {k: np.full(L, np.nan) for k in ("tau", "phi", "psi", "ca_angle", "ca_dihedral")}
    if L == 0:
        return out
    out["tau"] = _angle(chain.n, chain.ca, chain.c)
    if L < 2:
        return out
    link = np.linalg.norm(chain.c[:-1] - chain.n[1:], axis=1) < max_peptide   # i -> i+1 connected
    i = np.arange(1, L)                                   # residues with a predecessor
    ok = link
    phi = _dihedral(chain.c[i - 1], chain.n[i], chain.ca[i], chain.c[i])
    out["phi"][i[ok]] = phi[ok]
    j = np.arange(0, L - 1)                               # residues with a successor
    psi = _dihedral(chain.n[j], chain.ca[j], chain.c[j], chain.n[j + 1])
    out["psi"][j[link]] = psi[link]
    if L >= 3:
        k = np.arange(1, L - 1)
        ok3 = link[k - 1] & link[k]
        ang = _angle(chain.ca[k - 1], chain.ca[k], chain.ca[k + 1])
        out["ca_angle"][k[ok3]] = ang[ok3]
    if L >= 4:
        k = np.arange(1, L - 2)
        ok4 = link[k - 1] & link[k] & link[k + 1]
        dih = _dihedral(chain.ca[k - 1], chain.ca[k], chain.ca[k + 1], chain.ca[k + 2])
        out["ca_dihedral"][k[ok4]] = dih[ok4]
    return out


def sequence(chain: Chain) -> str:
    """One-letter sequence of the residues kept in the chain (X for unknown)."""
    out = []
    for r in chain.resnames:
        info = gemmi.find_tabulated_residue(r)
        code = info.one_letter_code.upper() if info is not None else "X"
        out.append(code if code.isalpha() and code != "?" else "X")
    return "".join(out)


def map_to_reference(chain: Chain, ref_seq: str) -> tuple[np.ndarray, float]:
    """Align the chain's sequence to a reference sequence (e.g. UniProt) and return, for every
    residue position, its 0-based index in the reference (-1 if unaligned), plus the identity
    over aligned positions. Lets structures of the same protein with different constructs,
    tags, mutations and missing loops be compared position by position."""
    q = sequence(chain)
    res = gemmi.align_string_sequences(list(q), list(ref_seq), [])
    pos = np.full(len(q), -1)
    i = j = same = n = 0
    # walk the CIGAR (M = aligned pair, I = in query only, D = in reference only)
    num = ""
    for ch in res.cigar_str():
        if ch.isdigit():
            num += ch
            continue
        k = int(num or 1); num = ""
        if ch == "M":
            for _ in range(k):
                pos[i] = j
                same += q[i] == ref_seq[j]; n += 1
                i += 1; j += 1
        elif ch == "I":
            i += k
        elif ch == "D":
            j += k
    return pos, (same / n if n else 0.0)
