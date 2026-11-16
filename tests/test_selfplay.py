from collections import Counter

import numpy as np

from selfplay import MixedOpponent, PolicyPool


class Dummy:
    def act(self, core):
        return 0


def make_pool(n):
    pool = PolicyPool()
    pool.snaps = [Dummy() for _ in range(n)]
    return pool


def kinds(p_latest, p_past, pool_size=3, n=4000):
    opp = MixedOpponent(make_pool(pool_size), seed=0, p_latest=p_latest, p_past=p_past)
    rng = np.random.default_rng(0)
    c = Counter()
    for _ in range(n):
        opp.on_reset(rng)
        c[opp.kind] += 1
    return c


def test_baselines_only():
    assert set(kinds(0.0, 0.0)) == {"baseline"}


def test_pool_only_has_no_baseline():
    c = kinds(0.6, 0.4)
    assert "baseline" not in c
    assert 0.55 < c["latest"] / sum(c.values()) < 0.65


def test_default_mix_ratio():
    c = kinds(0.5, 0.3)
    n = sum(c.values())
    assert abs(c["latest"] / n - 0.5) < 0.04
    assert abs(c["past"] / n - 0.3) < 0.04
    assert abs(c["baseline"] / n - 0.2) < 0.04


def test_empty_pool_falls_back_to_baseline():
    assert set(kinds(0.5, 0.3, pool_size=0)) == {"baseline"}
