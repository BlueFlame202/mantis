"""Stage B dataset: non-redundant chains from a few contrasting CATH superfamilies.

Families were chosen from a scan of 24 candidates over PDB size, redundancy (30% identity
clusters), M-CSA catalytic coverage and multi-domain fraction (experiments/stage_b/family_scan.py).
Each family is sampled at one representative per 30%-identity cluster (resolution ≤ 2.5 Å,
80–1200 residues), plus every M-CSA reference chain in the family so catalytic ground truth
is present.

    micromamba run -n fgsd python -m experiments.stage_b.dataset --download
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass

from fgsd.annotate import fetch_mcsa
from fgsd.rcsb import download_cifs, entities_in_entries, entity_chains, representatives

from ..paths import DATA

CIF_DIR = DATA / "cif_stage_b"
SET_FILE = DATA / "stage_b_set.json"

# Stage B sampling choices (the core defaults are the looser whole-PDB ones)
MAX_RES = 2.5        # Å
MIN_LEN = 80         # residues
MAX_LEN = 1200       # residues


@dataclass
class Family:
    cath: str
    name: str
    short: str
    role: str


# role: "catalytic" = functional-enrichment target; "control" = non-catalytic reuse control
FAMILIES = [
    Family("3.20.20.70", "TIM barrel (aldolase class I)", "TIM", "catalytic"),
    Family("3.40.50.720", "NAD(P)-binding Rossmann", "Rossmann", "catalytic"),
    Family("3.40.50.300", "P-loop NTPase", "Ploop", "catalytic"),
    Family("2.40.10.10", "Trypsin-like serine protease", "Trypsin", "catalytic"),
    Family("2.60.40.10", "Immunoglobulin-like beta sandwich", "Ig", "control"),
]


def build(families: list[Family] = FAMILIES, cutoff: int = 30, max_res: float = MAX_RES,
          min_len: int = MIN_LEN, max_len: int = MAX_LEN) -> dict:
    """Assemble the chain list (no downloads) and write data/stage_b_set.json."""
    mcsa = fetch_mcsa()
    mcsa_pdbs = sorted({r["pdb"] for e in mcsa for r in e["residues"]})

    chains: dict[str, dict] = {}
    summary = []
    for f in families:
        reps = representatives(f.cath, cutoff, max_res=max_res, min_len=min_len, max_len=max_len)
        cat = entities_in_entries(f.cath, mcsa_pdbs) if f.role == "catalytic" else []
        ids = sorted(set(reps) | set(cat))
        meta = entity_chains(ids)
        n_new = 0
        for eid, m in meta.items():
            pdb = eid.split("_")[0].upper()
            key = f"{pdb}.{m['auth_asym']}"
            if key in chains:
                chains[key]["families"].append(f.cath)
                continue
            chains[key] = {"pdb": pdb, "entity": eid, "asym": m["asym"], "auth_asym": m["auth_asym"],
                           "length": m["length"], "description": m["description"],
                           "families": [f.cath], "is_mcsa": eid in set(cat)}
            n_new += 1
        summary.append({"cath": f.cath, "name": f.name, "short": f.short, "role": f.role,
                        "representatives": len(reps), "mcsa_entities": len(cat),
                        "resolved": len(meta), "new_chains": n_new})
        print(f"{f.short:9s} reps={len(reps):5d} mcsa={len(cat):4d} resolved={len(meta):5d} new={n_new:5d}",
              file=sys.stderr)

    out = {"families": summary, "cutoff": cutoff, "chains": chains}
    SET_FILE.parent.mkdir(parents=True, exist_ok=True)
    SET_FILE.write_text(json.dumps(out, indent=1))
    print(f"total chains: {len(chains)}", file=sys.stderr)
    return out


def download(keys: list[str] | None = None, workers: int = 8) -> list[str]:
    """Download mmCIF files for the dataset into data/cif_stage_b; return keys whose file exists."""
    spec = json.loads(SET_FILE.read_text())
    keys = keys or sorted(spec["chains"])
    download_cifs([spec["chains"][k]["pdb"] for k in keys], CIF_DIR, workers)
    return [k for k in keys if (CIF_DIR / f"{spec['chains'][k]['pdb']}.cif.gz").exists()]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="also download structures")
    ap.add_argument("--cutoff", type=int, default=30, help="sequence-identity cutoff for representatives")
    a = ap.parse_args()
    if not SET_FILE.exists() or not a.download:
        build(cutoff=a.cutoff)
    if a.download:
        keys = download()
        print(f"{len(keys)} chains with structures")
