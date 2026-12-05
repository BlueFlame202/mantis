import numpy as np
import pytest

from fgsd.align import Params, local_matches
from fgsd.decompose import decompose
from fgsd.rcsb import CIF_DIR, fetch_cif
from fgsd.structure import concat, load_chain, random_rotation


def _load(iid):
    pdb, ch = iid.split(".")
    fetch_cif(pdb)
    return load_chain(CIF_DIR / f"{pdb}.cif", ch)


@pytest.fixture(scope="module")
def domains():
    return {"SH3": _load("1SHF.A"), "SH2": _load("1SHA.A"), "UBQ": _load("1UBQ.A")}


def _place(c, rng, shift):
    return c.transformed(random_rotation(rng), rng.normal(size=3) * 5 + shift)


def _run(chains):
    ms = [m for i in range(len(chains)) for j in range(i + 1, len(chains))
          for m in local_matches(chains[i], chains[j], Params())]
    return decompose(chains, ms)


def test_self_is_one_generator(domains):
    rng = np.random.default_rng(0)
    a = domains["SH2"]
    b = _place(a, rng, 0).subset(np.arange(len(a)), name="copy")
    dec = _run([a, b])
    assert dec.words[a.name] == dec.words["copy"]
    assert len(dec.words[a.name]) == 1


def _chimeras(domains, rng):
    sh3, sh2, ubq = domains["SH3"], domains["SH2"], domains["UBQ"]
    ab = concat([_place(sh3, rng, 0), _place(sh2, rng, [40, 0, 0])], "A+B")
    ac = concat([_place(sh3, rng, 0), _place(ubq, rng, [0, 40, 0])], "A+C")
    b = _place(sh2, rng, 0).subset(np.arange(len(sh2)), name="B")
    c = _place(ubq, rng, 0).subset(np.arange(len(ubq)), name="C")
    return [ab, ac, b, c]


def test_chimeras_recover_parts(domains):
    chains = _chimeras(domains, np.random.default_rng(1))
    dec = _run(chains)
    gA, gB = dec.words["A+B"]
    gA2, gC = dec.words["A+C"]
    assert gA == gA2                       # shared SH3 despite different relative pose
    assert dec.words["B"] == [gB]
    assert dec.words["C"] == [gC]
    assert len({gA, gB, gC}) == 3
    # segment boundaries land at the domain junction (±5 residues)
    ab_segs = [s for s in dec.segments if s.chain == "A+B"]
    assert abs(ab_segs[0].end - len(domains["SH3"])) <= 5


def test_rigid_invariance(domains):
    rng = np.random.default_rng(2)
    chains = _chimeras(domains, np.random.default_rng(1))
    moved = [c.transformed(random_rotation(rng), rng.normal(size=3) * 30) for c in chains]
    w1 = _run(chains).words
    w2 = _run(moved).words
    assert w1 == w2


def test_tandem_repeat_kept_separate(domains):
    """A+A+B: two full SH3 copies must stay two instances of one generator, not be fused."""
    rng = np.random.default_rng(3)
    sh3, sh2 = domains["SH3"], domains["SH2"]
    aab = concat([_place(sh3, rng, 0), _place(sh3, rng, [40, 0, 0]), _place(sh2, rng, [0, 40, 0])], "A+A+B")
    aa = concat([_place(sh3, rng, 0), _place(sh3, rng, [0, 0, 40])], "A+A")
    a = _place(sh3, rng, 0).subset(np.arange(len(sh3)), name="A")
    b = _place(sh2, rng, 0).subset(np.arange(len(sh2)), name="B")
    from fgsd.decompose import simplify
    dec = simplify(_run([aab, aa, a, b]))
    gA, gA2, gB = dec.words["A+A+B"]
    assert gA == gA2 != gB
    assert dec.words["A+A"] == [gA, gA]
    assert dec.words["A"] == [gA] and dec.words["B"] == [gB]


def test_mdl_picks_three_generators(domains):
    from fgsd.mdl import select_lambda
    chains = _chimeras(domains, np.random.default_rng(1))
    ms = [m for i in range(len(chains)) for j in range(i + 1, len(chains))
          for m in local_matches(chains[i], chains[j], Params())]
    lam, rows = select_lambda(chains, ms, lams=(5, 20, 60, 250, 1000, 5000))
    best = next(r for r in rows if r.lam == lam)
    assert best.n_generators == 3


def test_candidate_dp_matches_exact():
    from fgsd.decompose import segment_chain
    rng = np.random.default_rng(4)
    for _ in range(30):
        L, C = int(rng.integers(40, 200)), int(rng.integers(1, 8))
        S = np.zeros((L, C), dtype=np.int32)
        for c in range(C):                      # a few random blocks per column
            for _ in range(int(rng.integers(1, 4))):
                s = int(rng.integers(0, L - 10)); S[s:s + int(rng.integers(10, 80)), c] = 1
        cost = lambda cuts: sum(np.minimum(S[a:b].sum(0), (b - a) - S[a:b].sum(0)).sum() + 30 for a, b in cuts)
        assert cost(segment_chain(S, 30, 15, "change")) <= cost(segment_chain(S, 30, 15, "all")) + 1e-9


def test_coherent_grouping_breaks_link_chains(domains):
    """A~B and B~C (forced links) must not group A with C when A and C don't superpose."""
    from fgsd.decompose import Segment, coherent_groups
    rng = np.random.default_rng(5)
    sh3, ubq = domains["SH3"], domains["UBQ"]
    A = _place(sh3, rng, 0).subset(np.arange(len(sh3)), name="A")
    B = _place(sh3, rng, 0).subset(np.arange(len(sh3)), name="B")
    C = _place(ubq, rng, 0).subset(np.arange(len(ubq)), name="C")
    segs = [Segment("A", 0, len(A)), Segment("B", 0, len(B)), Segment("C", 0, len(C))]
    edges = [(0, 1, 1.0), (1, 2, 1.0)]          # B is the bridge; C is linked only through it
    lab = coherent_groups([A, B, C], segs, edges, cover=0.5, workers=2)
    assert lab[0] == lab[1]                       # the two SH3s stay together
    assert lab[2] != lab[0]                       # ubiquitin is split off
