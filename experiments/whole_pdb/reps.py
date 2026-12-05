"""The whole-PDB set: one representative chain per 30%-identity cluster (resolution ≤ 3.5 Å,
40–1500 residues, protein), with CATH superfamily labels. Cached in data/stage_c/reps.json;
delete that file to rebuild against the current PDB.
"""
from __future__ import annotations

import json
import sys

from fgsd.rcsb import cath_superfamilies, entity_chains, representatives

from ..paths import DATA

DIR = DATA / "stage_c"
REPS = DIR / "reps.json"


def build(cutoff: int = 30, max_res: float = 3.5, min_len: int = 40, max_len: int = 1500) -> dict:
    """{chain key: {pdb, entity, asym, auth_asym, length, description, cath}} for every
    representative; built once, then read from the cache."""
    if REPS.exists():
        return json.loads(REPS.read_text())
    DIR.mkdir(parents=True, exist_ok=True)
    ents = representatives(None, cutoff, max_res=max_res, min_len=min_len, max_len=max_len)
    print(f"{len(ents)} representatives", file=sys.stderr)
    meta = entity_chains(ents)
    chains = {}
    for eid, m in meta.items():
        pdb = eid.split("_")[0].upper()
        chains[f"{pdb}.{m['auth_asym']}"] = {"pdb": pdb, "entity": eid, "asym": m["asym"],
                                             "auth_asym": m["auth_asym"], "length": m["length"],
                                             "description": m["description"]}
    inst = {f"{v['pdb']}.{v['asym']}": k for k, v in chains.items()}
    cath = cath_superfamilies(sorted(inst))
    for iid, key in inst.items():
        chains[key]["cath"] = cath.get(iid, [])
    REPS.write_text(json.dumps(chains))
    print(f"{len(chains)} representative chains; {sum(bool(v['cath']) for v in chains.values())} with CATH labels",
          file=sys.stderr)
    return chains
