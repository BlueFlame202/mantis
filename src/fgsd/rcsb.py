"""Access to RCSB PDB: structure files, domain annotations, sequence-cluster representatives.

Everything here is generic data access; *which* chains an experiment uses (families,
resolution cutoffs, the pilot list) is decided in experiments/.

RCSB quirks handled here:
* a search with no results returns HTTP 204 with an empty body (treated as "no results");
* sequence-identity grouping only accepts 30/50/70/90/95/100 (anything else is HTTP 400);
* long `in` lists are rejected (HTTP 400), so id lists are sent in batches.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
CIF_DIR = ROOT / "data" / "cif"                 # default folder for single structures
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL = "https://data.rcsb.org/graphql"


# --------------------------------------------------------------------------- requests

def post(url: str, body: dict, tries: int = 4) -> dict:
    """POST a JSON query with retries; an empty 204 response means no results."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            raw = urllib.request.urlopen(req, timeout=300).read()
            return json.loads(raw) if raw.strip() else {"total_count": 0, "result_set": []}
        except urllib.error.HTTPError as e:
            if e.code == 204:
                return {"total_count": 0, "result_set": []}
            if attempt == tries - 1:
                raise
            time.sleep(2 + 3 * attempt)
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 + 3 * attempt)
    return {"total_count": 0, "result_set": []}


# --------------------------------------------------------------------------- query pieces

def cath_query(cath_id: str) -> dict:
    """Search node: chain instance annotated with this CATH superfamily (or any lineage id)."""
    return {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_polymer_instance_annotation.annotation_lineage.id",
            "operator": "exact_match", "value": cath_id}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_polymer_instance_annotation.type",
            "operator": "exact_match", "value": "CATH"}}]}


def quality_query(max_res: float, min_len: int, max_len: int) -> list[dict]:
    """Search nodes: resolution ≤ max_res (excludes NMR), length in range, protein only."""
    return [
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal",
            "value": max_res}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "entity_poly.rcsb_sample_sequence_length", "operator": "range",
            "value": {"from": min_len, "to": max_len}}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "entity_poly.rcsb_entity_polymer_type", "operator": "exact_match",
            "value": "Protein"}},
    ]


# --------------------------------------------------------------------------- structures

def fetch_cif(pdb: str, cif_dir: Path = CIF_DIR) -> Path:
    """Download one entry's mmCIF (uncompressed) unless present; return its path."""
    cif_dir = Path(cif_dir)
    cif_dir.mkdir(parents=True, exist_ok=True)
    out = cif_dir / f"{pdb.upper()}.cif"
    if not out.exists():
        r = requests.get(f"https://files.rcsb.org/download/{pdb.upper()}.cif", timeout=60)
        r.raise_for_status()
        out.write_text(r.text)
        time.sleep(0.2)
    return out


# --------------------------------------------------------------------------- annotations

_FEATURES_Q = """query($ids:[String!]!){ polymer_entity_instances(instance_ids:$ids){
  rcsb_id rcsb_polymer_instance_feature { type name feature_positions { beg_seq_id end_seq_id } } } }"""


def fetch_annotations(ids: list[str]) -> dict:
    """{instance_id: {"CATH": [(name, beg, end), ...], "ECOD": [...], "SCOP": [...]}},
    positions in label_seq_id numbering. Instance ids are PDB.label_asym."""
    r = requests.post(GRAPHQL, json={"query": _FEATURES_Q, "variables": {"ids": ids}}, timeout=60)
    r.raise_for_status()
    out = {}
    for inst in r.json()["data"]["polymer_entity_instances"] or []:
        d = {"CATH": [], "ECOD": [], "SCOP": []}
        for f in inst["rcsb_polymer_instance_feature"] or []:
            if f["type"] in d:
                for p in f["feature_positions"]:
                    d[f["type"]].append((f["name"] or "?", p["beg_seq_id"], p["end_seq_id"]))
        out[inst["rcsb_id"]] = d
    return out


_CATH_LINEAGE_Q = """query($ids:[String!]!){ polymer_entity_instances(instance_ids:$ids){
  rcsb_id
  rcsb_polymer_instance_annotation { type annotation_lineage { id depth } }
}}"""


def cath_superfamilies(instance_ids: list[str], batch: int = 200) -> dict[str, list[str]]:
    """instance id (PDB.label_asym) -> CATH superfamily ids (the depth-4 lineage nodes)."""
    out = {}
    for k in range(0, len(instance_ids), batch):
        d = post(GRAPHQL, {"query": _CATH_LINEAGE_Q, "variables": {"ids": instance_ids[k:k + batch]}})
        for inst in (d.get("data") or {}).get("polymer_entity_instances") or []:
            sf = set()
            for a in inst.get("rcsb_polymer_instance_annotation") or []:
                if a.get("type") != "CATH":
                    continue
                for node in a.get("annotation_lineage") or []:
                    if node.get("depth") == 4:
                        sf.add(node["id"])
            out[inst["rcsb_id"]] = sorted(sf)
        print(f"\r  CATH labels {min(k + batch, len(instance_ids))}/{len(instance_ids)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return out


# --------------------------------------------------------------------------- representatives

def representatives(cath_id: str | None = None, cutoff: int = 30, max_res: float = 3.5,
                    min_len: int = 40, max_len: int = 1500, page: int = 10000) -> list[str]:
    """One polymer-entity id per sequence-identity cluster (RCSB picks the representative),
    within one CATH superfamily or, with cath_id=None, across the whole PDB."""
    nodes = ([cath_query(cath_id)] if cath_id else []) + quality_query(max_res, min_len, max_len)
    out, start = [], 0
    while True:
        d = post(SEARCH, {"query": {"type": "group", "logical_operator": "and", "nodes": nodes},
                          "return_type": "polymer_entity",
                          "request_options": {
                              "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": cutoff},
                              "group_by_return_type": "representatives",
                              "paginate": {"start": start, "rows": page}}})
        got = [r["identifier"] for r in d.get("result_set", [])]
        out += got
        total = d.get("group_by_count") or 0
        start += page
        if not got or start >= total:
            break
    return out


def entities_in_entries(cath_id: str, pdbs: list[str], batch: int = 100) -> list[str]:
    """Polymer-entity ids within a CATH superfamily whose PDB entry is in `pdbs`
    (used to pull in M-CSA reference chains). No quality filters are applied."""
    out = []
    for k in range(0, len(pdbs), batch):
        body = {"query": {"type": "group", "logical_operator": "and", "nodes": [
                    cath_query(cath_id),
                    {"type": "terminal", "service": "text", "parameters": {
                        "attribute": "rcsb_entry_container_identifiers.entry_id",
                        "operator": "in", "value": pdbs[k:k + batch]}}]},
                "return_type": "polymer_entity",
                "request_options": {"paginate": {"start": 0, "rows": 10000}}}
        out += [r["identifier"] for r in post(SEARCH, body).get("result_set", [])]
    return out


_ENTITY_Q = """query($ids:[String!]!){ polymer_entities(entity_ids:$ids){
  rcsb_id
  rcsb_polymer_entity_container_identifiers { asym_ids auth_asym_ids }
  entity_poly { rcsb_sample_sequence_length }
  rcsb_polymer_entity { pdbx_description }
}}"""


def entity_chains(entity_ids: list[str], batch: int = 200) -> dict[str, dict]:
    """entity id -> {asym, auth_asym, length, description} for its first chain instance.
    Both chain ids are returned: CATH uses label ids, M-CSA uses author ids."""
    out = {}
    for k in range(0, len(entity_ids), batch):
        d = post(GRAPHQL, {"query": _ENTITY_Q, "variables": {"ids": entity_ids[k:k + batch]}})
        for e in d.get("data", {}).get("polymer_entities") or []:
            ids = e.get("rcsb_polymer_entity_container_identifiers") or {}
            asyms, auths = ids.get("asym_ids") or [], ids.get("auth_asym_ids") or []
            if not asyms or not auths:
                continue
            out[e["rcsb_id"]] = {
                "asym": asyms[0], "auth_asym": auths[0],
                "length": (e.get("entity_poly") or {}).get("rcsb_sample_sequence_length"),
                "description": (e.get("rcsb_polymer_entity") or {}).get("pdbx_description"),
            }
        print(f"\r  entity metadata {min(k + batch, len(entity_ids))}/{len(entity_ids)}",
              end="", file=sys.stderr)
    print(file=sys.stderr)
    return out


def download_cifs(pdbs: list[str], cif_dir: Path, workers: int = 8) -> set[str]:
    """Download gzipped mmCIF files for many entries in parallel threads (existing files are
    skipped; three attempts each). Returns the PDB ids whose file is now present."""
    from concurrent.futures import ThreadPoolExecutor

    cif_dir = Path(cif_dir)
    cif_dir.mkdir(parents=True, exist_ok=True)
    wanted = sorted({p.upper() for p in pdbs})

    def one(pdb):
        out = cif_dir / f"{pdb}.cif.gz"
        if out.exists() and out.stat().st_size > 0:
            return pdb
        for attempt in range(3):
            try:
                out.write_bytes(urllib.request.urlopen(
                    f"https://files.rcsb.org/download/{pdb}.cif.gz", timeout=120).read())
                return pdb
            except Exception:
                time.sleep(1 + attempt)
        return None

    ok, done = set(), 0
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(one, wanted):
            done += 1
            if r:
                ok.add(r)
            if done % 100 == 0 or done == len(wanted):
                print(f"\r  download {done}/{len(wanted)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return ok


def uniprot_entities(accession: str, max_res: float = 2.8) -> list[str]:
    """Polymer-entity ids mapped to a UniProt accession (by RCSB/SIFTS), from structures at or
    better than max_res Å (which excludes NMR). Fusion constructs are included; map residues
    with fgsd.structure.map_to_reference to keep only the part matching the accession."""
    q = {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
            "operator": "exact_match", "value": accession}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name",
            "operator": "exact_match", "value": "UniProt"}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": max_res}}]}
    d = post(SEARCH, {"query": q, "return_type": "polymer_entity",
                      "request_options": {"paginate": {"start": 0, "rows": 10000}}})
    return [r["identifier"] for r in d.get("result_set", [])]


def uniprot_sequence(accession: str) -> str:
    """Canonical sequence of a UniProt entry (UniProt REST API)."""
    r = requests.get(f"https://rest.uniprot.org/uniprotkb/{accession}.fasta", timeout=60)
    r.raise_for_status()
    return "".join(r.text.splitlines()[1:])
