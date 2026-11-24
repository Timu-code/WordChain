from build_structure_vocab import select


def test_select_picks_low_mid_high_with_gaps():
    cands = [dict(p=p, n=40) for p in (0.55, 0.60, 0.70, 0.78, 0.85, 0.92)]
    lo, mid, hi = select(cands)
    assert (lo["p"], hi["p"]) == (0.55, 0.92)
    assert 0.55 < mid["p"] < 0.92 and abs(mid["p"] - 0.735) <= 0.05


def test_select_with_few_candidates_returns_them():
    assert len(select([dict(p=0.7), dict(p=0.8)])) == 2
