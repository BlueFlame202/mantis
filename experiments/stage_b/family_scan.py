"""Reproduce data/family_scan.json: the scan used to pick the Stage B families.

For each candidate CATH superfamily, query RCSB for
  inst     number of polymer chains (instances) annotated with that superfamily
  c30/c50  number of sequence clusters at 30% / 50% identity (RCSB only offers
           30/50/70/90/95/100; 50% stands in for the 40% originally intended)
  ent      number of polymer entities
  mcsa     number of M-CSA entries whose reference PDB chain falls in the superfamily
No resolution or length filters are applied (the Stage B dataset adds those later).

PDB grows weekly, so counts drift upward over time; compare against the committed snapshot
with --out to see by how much.

  micromamba run -n fgsd python -m experiments.stage_b.family_scan                  # overwrite data/family_scan.json
  micromamba run -n fgsd python -m experiments.stage_b.family_scan --out new.json   # write elsewhere and diff
"""
import argparse
import json
import sys
import time
from pathlib import Path

from fgsd.annotate import fetch_mcsa
from fgsd.rcsb import SEARCH, cath_query, post

from experiments.paths import DATA

# The 24 candidates, in the order of the original scan. Names are short labels for the table.
CANDIDATES = {
    "3.40.50.300": "P-loop NTPase",
    "1.10.510.10": "Kinase C-lobe (transferase dom 1)",
    "3.30.200.20": "Kinase N-lobe (phosphorylase kinase dom 1)",
    "2.40.10.10": "Trypsin-like serine protease",
    "3.20.20.70": "TIM barrel aldolase class I",
    "3.40.50.720": "NAD(P)-binding Rossmann",
    "1.10.630.10": "Cytochrome P450",
    "3.40.50.1820": "Alpha/beta hydrolase",
    "3.40.710.10": "Beta-lactamase/transpeptidase",
    "2.60.40.10": "Immunoglobulin-like",
    "1.10.490.10": "Globin-like",
    "3.10.20.90": "Ubiquitin-like",
    "3.40.640.10": "PLP-dependent transferase major dom",
    "3.60.21.10": "Metallophosphoesterase",
    "3.90.70.10": "Cysteine proteinase (papain-like)",
    "1.20.1250.20": "MFS transporter",
    "3.30.420.10": "Ribonuclease H-like",
    "2.30.30.40": "SH3-like barrel",
    "3.30.505.10": "SH2-like",
    "1.10.287.70": "Helix hairpin bin (misc)",
    "3.40.50.150": "Vaccinia/SAM-dependent methyltransferase",
    "2.60.120.10": "Jelly roll",
    "3.50.50.60": "FAD/NAD(P)-binding domain",
    "1.20.5.170": "Single alpha-helix / coiled coil",
}


def n_instances(cid: str) -> int:
    return post(SEARCH, {"query": cath_query(cid), "return_type": "polymer_instance",
                         "request_options": {"paginate": {"start": 0, "rows": 1}}})["total_count"]


def n_clusters(cid: str, cutoff: int) -> tuple[int, int]:
    """(clusters at `cutoff`% identity, polymer entities)."""
    d = post(SEARCH, {"query": cath_query(cid), "return_type": "polymer_entity",
                      "request_options": {
                          "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": cutoff},
                          "group_by_return_type": "representatives",
                          "paginate": {"start": 0, "rows": 1}}})
    return d.get("group_by_count") or 0, d["total_count"]


def mcsa_instances(cid: str, pdbs: list[str], batch: int = 100) -> list[str]:
    """Instances in this superfamily whose entry is an M-CSA reference. RCSB rejects long
    `in` lists (HTTP 400), so the PDB list is sent in batches."""
    out = []
    for k in range(0, len(pdbs), batch):
        body = {"query": {"type": "group", "logical_operator": "and", "nodes": [
                    cath_query(cid),
                    {"type": "terminal", "service": "text", "parameters": {
                        "attribute": "rcsb_entry_container_identifiers.entry_id",
                        "operator": "in", "value": pdbs[k:k + batch]}}]},
                "return_type": "polymer_instance",
                "request_options": {"paginate": {"start": 0, "rows": 5000},
                                    "results_content_type": ["experimental"]}}
        out += [r["identifier"] for r in post(SEARCH, body).get("result_set", [])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA / "family_scan.json"))
    a = ap.parse_args()

    mcsa = fetch_mcsa()                                  # data/mcsa.json (downloaded if missing)
    pdb2mcsa: dict[str, set[int]] = {}
    for e in mcsa:
        for r in e["residues"]:
            pdb2mcsa.setdefault(r["pdb"], set()).add(e["mcsa"])
    pdbs = sorted(pdb2mcsa)
    print(f"M-CSA reference PDBs: {len(pdbs)}", file=sys.stderr)

    print(f"{'CATH':14s} {'instances':>9s} {'c30':>5s} {'c50':>5s} {'ent':>6s} {'M-CSA':>6s}  name")
    rows = []
    for cid, name in CANDIDATES.items():
        ni = n_instances(cid)
        c30, ent = n_clusters(cid, 30)
        c50, _ = n_clusters(cid, 50)
        ms = set()
        for iid in mcsa_instances(cid, pdbs) if ni else []:
            ms |= pdb2mcsa.get(iid.split(".")[0].upper(), set())
        rows.append({"cath": cid, "name": name, "inst": ni, "c30": c30, "c50": c50, "ent": ent,
                     "mcsa": len(ms), "mcsa_ids": sorted(ms)})
        print(f"{cid:14s} {ni:9d} {c30:5d} {c50:5d} {ent:6d} {len(ms):6d}  {name}", flush=True)
        time.sleep(0.2)

    Path(a.out).write_text(json.dumps(rows, indent=1))
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
