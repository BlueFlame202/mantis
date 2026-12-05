"""The pilot set: 26 chains chosen because the right answer is known.

SH3/SH2/kinase signalling proteins whose domain architecture is textbook, with every domain
present both alone and in combination (which is what lets subtraction separate them), plus
three unrelated controls. Ground truth: CATH domain boundaries from RCSB.

    micromamba run -n fgsd python -m experiments.pilot.chains     # download structures + annotations
"""
from __future__ import annotations

import json

from fgsd.rcsb import CIF_DIR, fetch_annotations, fetch_cif

from ..paths import DATA

ANN_FILE = DATA / "annotations.json"

# instance id = PDB.label_asym_id
PILOT = {
    # SH3-SH2-kinase
    "2SRC.A": "Src", "1FMK.A": "Src", "1Y57.A": "Src", "2PTK.A": "Src(chicken)",
    "1QCF.A": "Hck", "1AD5.A": "Hck", "1OPK.A": "Abl",
    # SH3-SH2-SH3 / SH3-SH2
    "1GRI.A": "Grb2", "1LCK.A": "Lck(SH3-SH2)", "2ABL.A": "Abl(SH3-SH2)",
    # single SH3
    "1SHF.A": "Fyn SH3", "1CKA.A": "Crk SH3", "1ABO.A": "Abl SH3",
    # single SH2
    "1SHA.A": "Src SH2", "1LKK.A": "Lck SH2", "1JYR.A": "Grb2 SH2",
    # kinase domain only
    "1ATP.A": "PKA", "1M17.A": "EGFR", "1IR3.A": "InsR", "1HCK.A": "CDK2",
    "3LCK.A": "Lck kinase", "1IEP.A": "Abl kinase", "1K2P.A": "Btk kinase",
    # unrelated controls
    "2LZM.A": "T4 lysozyme", "1UBQ.A": "ubiquitin", "1TIM.A": "TIM barrel",
}


def fetch_pilot(ids: dict[str, str] = PILOT) -> dict:
    """Download every pilot structure (into data/cif) and its CATH/ECOD/SCOP annotations
    (into data/annotations.json)."""
    for iid in ids:
        fetch_cif(iid.split(".")[0], CIF_DIR)
    ann = fetch_annotations(list(ids))
    ANN_FILE.write_text(json.dumps(ann, indent=1))
    return ann


if __name__ == "__main__":
    ann = fetch_pilot()
    for iid, label in PILOT.items():
        a = ann.get(iid, {})
        print(f"{iid:8s} {label:15s} CATH:", [(n[:25], b, e) for n, b, e in a.get("CATH", [])])
