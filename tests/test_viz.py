"""The subtraction recorder must show the computation actually used."""
import json

import gemmi
import numpy as np
import pytest

from fgsd.align import Params, local_matches
from fgsd.viz.trace import load_spec, save, trace_pair


@pytest.fixture(scope="module")
def src_grb2():
    return load_spec("2SRC.A"), load_spec("1GRI.A")


def test_trace_matches_local_matches(src_grb2):
    A, B = src_grb2
    tr = trace_pair(A, B, Params())
    accepted = [x["match"] for x in tr["passes"] if x.get("accepted")]
    ms = local_matches(A, B, Params())
    assert len(accepted) == len(ms) == 2                    # SH2, then SH3
    for m, a in zip(ms, accepted):
        assert np.array_equal(m.idx_a, a["idx_a"]) and np.array_equal(m.idx_b, a["idx_b"])
        assert abs(m.rmsd - a["rmsd"]) < 1e-3
    # every pass after the first only sees residues not matched before
    first = set(accepted[0]["idx_a"])
    assert first.isdisjoint(tr["passes"][1]["remaining_a"])
    # verdict counts add up to the aligned pairs
    for x in tr["passes"]:
        if "refined" in x:
            assert sum(x["refined"]["counts"].values()) == x["align"]["n_aligned"]
    # leftovers are exactly the unmatched residues
    matched_a = {i for a in accepted for i in a["idx_a"]}
    assert set(tr["a_only"]) == set(range(len(A))) - matched_a


def test_saved_files_line_up(tmp_path, src_grb2):
    A, B = src_grb2
    tr = save(A, B, tmp_path)
    assert json.loads((tmp_path / "trace.json").read_text())["A"]["n_res"] == len(A)
    for tag, c in (("A", A), ("B", B)):
        st = gemmi.read_structure(str(tmp_path / f"{tag}.pdb"))
        res = list(st[0][0])
        assert len(res) == len(c)                            # one residue per trace position
        assert [r.seqid.num for r in res] == list(range(1, len(c) + 1))
        assert [r.name for r in res] == c.resnames
        ca = np.array([r["CA"][0].pos.tolist() for r in res])
        assert np.allclose(ca, c.ca, atol=1e-3)              # same coordinates as the computation
        assert sum(len(r) for r in res) > 3 * len(c)         # full atoms, not just backbone
