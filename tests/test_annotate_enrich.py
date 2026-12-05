"""Tests for functional annotation and the enrichment statistics.

The annotation test is a regression guard on residue numbering: M-CSA uses author
numbering, and a silent off-by-one there would invalidate every Stage B result.
"""
import numpy as np
import pytest

from fgsd.annotate import Sites, binding_mask, catalytic_mask, mcsa_index
from fgsd.decompose import Decomposition, Segment
from fgsd.enrich import bh, concentration, enrichment
from fgsd.rcsb import CIF_DIR, fetch_cif
from fgsd.structure import Chain, load_chain


def test_mcsa_author_numbering_chymotrypsin():
    """1YPH carries the textbook triad: His57/Asp102 on chain C, Ser195 on chain E."""
    idx = mcsa_index()
    path = fetch_cif("1YPH")
    got = {}
    for auth in ("C", "E"):
        c = load_chain(path, None, auth_chain=auth, name=f"1YPH.{auth}")
        mask, unmatched, mismatched = catalytic_mask(c, idx[("1YPH", auth)])
        assert unmatched == 0 and mismatched == 0
        got[auth] = {(c.resnames[i], int(c.auth_ids[i])) for i in np.nonzero(mask)[0]}
    assert ("HIS", 57) in got["C"] and ("ASP", 102) in got["C"]
    assert ("SER", 195) in got["E"]


def test_catalytic_mask_rejects_wrong_numbering():
    """A record whose code does not match the residue at that position is not counted."""
    path = CIF_DIR / "1ATP.cif"
    if not path.exists():
        pytest.skip("1ATP not downloaded")
    c = load_chain(path, "A", auth_chain="E", name="1ATP.E")
    good = [{"auth": 166, "code": "ASP"}]
    bad = [{"auth": 166, "code": "TRP"}]       # 166 is ASP, so TRP must be rejected
    assert catalytic_mask(c, good)[0].sum() == 1
    m, _, mismatched = catalytic_mask(c, bad)
    assert m.sum() == 0 and mismatched == 1


def test_binding_mask_finds_atp_site():
    """PKA's ATP contacts include the glycine-rich loop (author residues 49-57)."""
    path = CIF_DIR / "1ATP.cif"
    if not path.exists():
        pytest.skip("1ATP not downloaded")
    c = load_chain(path, "A", auth_chain="E", name="1ATP.E")
    mask, ligands = binding_mask(c)
    assert "ATP" in ligands
    hit = {int(c.auth_ids[i]) for i in np.nonzero(mask)[0]}
    assert {50, 51, 52, 53, 55} <= hit          # GxGxxG motif
    assert "MN" not in ligands                  # single ions are filtered out


def test_bh_monotone_and_bounded():
    p = np.array([0.001, 0.01, 0.02, 0.5, 0.9])
    q = bh(p)
    assert np.all(q >= p - 1e-12) and np.all(q <= 1.0)
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)


def _toy(n_chains=12, L=200, seg=(40, 60), planted=True, seed=0):
    """Chains where, if planted, every annotated residue sits inside one generator's window."""
    rng = np.random.default_rng(seed)
    chains, sites, segments, members = [], {}, [], []
    for k in range(n_chains):
        name = f"C{k}"
        z = np.zeros((L, 3))
        chains.append(Chain(name, ["ALA"] * L, np.arange(1, L + 1), z, z.copy(), z.copy(),
                            {"path": None}, np.arange(1, L + 1)))
        cat = np.zeros(L, bool)
        where = rng.integers(seg[0], seg[1], size=3) if planted else rng.integers(0, L, size=3)
        cat[where] = True
        sites[name] = Sites(cat, np.zeros(L, bool))
        members.append(len(segments))
        segments.append(Segment(name, seg[0], seg[1], 0))
        segments.append(Segment(name, 0, seg[0], 1))
    dec = Decomposition(segments, {c.name: [0, 1] for c in chains},
                        {0: members, 1: [i + 1 for i in members]})
    return chains, dec, sites


def test_enrichment_detects_planted_signal():
    chains, dec, sites = _toy(planted=True)
    rows = enrichment(chains, dec, sites, n_null=2000, min_instances=3)
    g0 = next(r for r in rows if r.generator == 0)
    assert g0.enrichment > 3 and g0.q_window < 0.01 and g0.p_shift < 0.01
    assert g0.captured == pytest.approx(1.0)


def test_enrichment_null_when_unplanted():
    chains, dec, sites = _toy(planted=False, seed=7)
    rows = enrichment(chains, dec, sites, n_null=2000, min_instances=3)
    assert all(r.q_window > 0.05 for r in rows)


def test_vacuous_generator_is_dropped():
    """A segment that fills its chain gives the null no freedom, so it must not be tested."""
    chains, dec, sites = _toy(seg=(0, 200), planted=True)
    rows = enrichment(chains, dec, sites, n_null=200, min_instances=3)
    assert all(r.generator != 0 for r in rows)


def test_concentration_curve_is_cumulative():
    chains, dec, sites = _toy(planted=True)
    c = concentration(chains, dec, sites)
    fa = [p["frac_annotated"] for p in c["curve"]]
    assert fa == sorted(fa) and fa[-1] == pytest.approx(1.0)


def test_exact_matches_permutation():
    """Exact p-values agree with a large permutation run where the latter is resolvable."""
    chains, dec, sites = _toy(planted=False, seed=11)
    for c in chains:                                  # give the null something to do
        sites[c.name].catalytic[100:104] = True
    ex = {r.generator: r for r in enrichment(chains, dec, sites, method="exact", min_instances=3)}
    pm = {r.generator: r for r in enrichment(chains, dec, sites, method="perm", n_null=20000,
                                             min_instances=3, seed=1)}
    for g in ex:
        assert ex[g].null_density == pytest.approx(pm[g].null_density, rel=0.05, abs=1e-3)
        if ex[g].p_window > 0.01:
            assert ex[g].p_window == pytest.approx(pm[g].p_window, abs=0.02)


def test_exact_has_no_permutation_floor():
    chains, dec, sites = _toy(planted=True, n_chains=30)
    r = next(r for r in enrichment(chains, dec, sites, method="exact", min_instances=3) if r.generator == 0)
    assert r.p_window < 1e-6                          # a permutation test with 2000 draws can't go below 5e-4


def test_independent_filter_drops_unannotated_generators():
    chains, dec, sites = _toy(planted=True)
    for c in chains[:10]:                       # only 2 chains keep annotations
        sites[c.name].catalytic[:] = False
    assert enrichment(chains, dec, sites, min_instances=3, min_annotated_chains=3) == []
    assert enrichment(chains, dec, sites, min_instances=3, min_annotated_chains=2) != []
