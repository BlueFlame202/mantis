"""Functional annotations per chain: catalytic residues (M-CSA) and ligand-binding residues.

Catalytic residues come from M-CSA, which numbers them in *author* numbering, so they are
matched against `Chain.auth_ids` and the three-letter code is verified; a mismatch is
reported rather than silently accepted (wrong numbering would invalidate the whole test).

Ligand-binding residues are computed from the structure itself: any residue with a
heavy atom within `cutoff` of a non-water, non-ion HETATM group of at least `min_atoms`
atoms. That avoids a second external database and keeps the definition explicit.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np

from .structure import Chain

ROOT = Path(__file__).resolve().parents[2]
MCSA_FILE = ROOT / "data" / "mcsa.json"
MCSA_API = "https://www.ebi.ac.uk/thornton-srv/m-csa/api/entries/?format=json&page=1&page_size=100"

# groups that are solvent / cryoprotectant / buffer rather than functional ligands
JUNK = {
    "HOH", "DOD", "GOL", "EDO", "PEG", "PGE", "PG4", "1PE", "2PE", "P6G", "MPD", "DMS",
    "SO4", "PO4", "CL", "BR", "IOD", "NA", "K", "LI", "CS", "RB", "ACT", "ACY", "FMT",
    "TRS", "EPE", "MES", "BME", "IMD", "CIT", "FLC", "TLA", "MLI", "NO3", "AZI", "CO3",
    "SCN", "BCT", "OXL", "SIN", "NH4", "UNX", "UNL", "PEO", "BU3", "MRD", "IPA", "ETA",
}


def fetch_mcsa(path: Path = MCSA_FILE) -> list[dict]:
    """Download the M-CSA catalytic residue set (cached)."""
    if path.exists():
        return json.loads(path.read_text())
    out, url, n = [], MCSA_API, 0
    while url:
        for attempt in range(4):
            try:
                d = json.load(urllib.request.urlopen(url, timeout=120))
                break
            except Exception as e:  # transient API errors
                if attempt == 3:
                    raise
                print(f"  retry ({e})", file=sys.stderr)
                time.sleep(2 + 2 * attempt)
        for e in d["results"]:
            res = []
            for r in e.get("residues", []):
                roles = r.get("roles_summary", "")
                for rc in r.get("residue_chains", []):
                    if rc.get("pdb_id") and rc.get("auth_resid") is not None:
                        res.append({"pdb": rc["pdb_id"].upper(), "chain": rc.get("chain_name"),
                                    "auth": rc["auth_resid"], "code": (rc.get("code") or "").upper(),
                                    "roles": roles})
            out.append({"mcsa": e["mcsa_id"], "name": e.get("enzyme_name"),
                        "ec": (e.get("reaction") or {}).get("ec"), "residues": res})
        n += len(d["results"])
        print(f"\r  M-CSA {n}/{d['count']}", end="", file=sys.stderr)
        url = d.get("next")
    print(file=sys.stderr)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def mcsa_index(entries: list[dict] | None = None) -> dict[tuple[str, str], list[dict]]:
    """(PDB, author chain) -> catalytic residue records."""
    idx: dict[tuple[str, str], list[dict]] = {}
    for e in entries if entries is not None else fetch_mcsa():
        for r in e["residues"]:
            idx.setdefault((r["pdb"], r["chain"]), []).append(dict(r, mcsa=e["mcsa"], name=e["name"]))
    return idx


@dataclass
class Sites:
    """Per-residue boolean masks over a chain's residues."""
    catalytic: np.ndarray
    binding: np.ndarray
    ligands: list[str] = field(default_factory=list)
    n_catalytic_unmatched: int = 0
    n_catalytic_mismatched: int = 0


THREE = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU",
         "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"}


def catalytic_mask(chain: Chain, records: list[dict]) -> tuple[np.ndarray, int, int]:
    """Mask of M-CSA catalytic residues. Returns (mask, n_unmatched, n_code_mismatch).

    A record is only accepted when the residue name at that author number matches M-CSA's
    three-letter code (modified residues, whose code M-CSA reports as the parent type, are
    accepted when the position exists but the name differs only by modification).
    """
    mask = np.zeros(len(chain), bool)
    if chain.auth_ids is None:
        raise ValueError("chain has no author numbering; load with load_chain(..., auth_chain=...)")
    unmatched = mismatched = 0
    for r in records:
        i = np.nonzero(chain.auth_ids == r["auth"])[0]
        if len(i) == 0:
            unmatched += 1
            continue
        got = chain.resnames[i[0]].upper()
        want = r["code"].upper()
        if want in THREE and got != want:
            # tolerate a modified residue standing in for its parent type
            if got in THREE:
                mismatched += 1
                continue
        mask[i[0]] = True
    return mask, unmatched, mismatched


def binding_mask(chain: Chain, path: str | Path | None = None, cutoff: float = 4.5,
                 min_atoms: int = 6) -> tuple[np.ndarray, list[str]]:
    """Mask of residues contacting a functional ligand, computed from the structure.

    `min_atoms` drops single ions and tiny fragments; JUNK drops solvent and buffers.
    Contacts are measured on all heavy atoms, so side-chain contacts count even though the
    Chain object itself stores only backbone atoms.
    """
    path = path or chain.meta.get("path")
    if path is None:
        raise ValueError("no structure path for binding sites")
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    model = st[0]
    label_asym = chain.meta.get("label_asym")

    ligands = []
    for ch in model:
        for res in ch:
            info = gemmi.find_tabulated_residue(res.name)
            if res.name in JUNK or res.is_water():
                continue
            if info is not None and (info.is_amino_acid() or info.is_nucleic_acid()):
                continue
            if sum(1 for a in res if a.element != gemmi.Element("H")) >= min_atoms:
                ligands.append((ch.name, res))
    mask = np.zeros(len(chain), bool)
    if not ligands:
        return mask, []

    ns = gemmi.NeighborSearch(model, st.cell, cutoff + 1).populate()
    pos = {int(s): i for i, s in enumerate(chain.seq_ids)}
    names = set()
    for _, res in ligands:
        touched = False
        for a in res:
            for mark in ns.find_atoms(a.pos, "\0", radius=cutoff):
                cra = mark.to_cra(model)
                if label_asym is not None and cra.residue.subchain != label_asym:
                    continue
                if cra.residue.label_seq is None:
                    continue
                i = pos.get(int(cra.residue.label_seq))
                if i is not None:
                    mask[i] = True
                    touched = True
        if touched:
            names.add(res.name)
    return mask, sorted(names)


def annotate(chain: Chain, mcsa_records: list[dict] | None = None, **kw) -> Sites:
    cat = np.zeros(len(chain), bool)
    un = mm = 0
    if mcsa_records:
        cat, un, mm = catalytic_mask(chain, mcsa_records)
    bind, ligs = binding_mask(chain, **kw)
    return Sites(cat, bind, ligs, un, mm)
