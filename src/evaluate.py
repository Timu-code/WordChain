"""정책 간 대전 평가. 선공/후공을 번갈아 배정하고 승률과 신뢰구간을 낸다."""
import math

import numpy as np

from env import WordChainCore


def wilson(wins, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def _start_word(core, rng):
    while True:
        w = int(rng.integers(core.n))
        if core.eff[core.last[w]] - core.self_follow[w] >= 1:
            return w


def play_game(core, pol0, pol1, rng):
    """시작 단어 후 pol0이 먼저 둔다. 반환: (승자 0/1, 길이)."""
    core.reset_state()
    core.play_word(_start_word(core, rng))
    pols = (pol0, pol1)
    mover = 0
    while True:
        core.mover = mover
        if core.n_options() == 0:
            return 1 - mover, core.n_used
        core.play_word(pols[mover].act(core))
        mover = 1 - mover


def play(pol_a, pol_b, words, n_games=1000, seed=0, dueum=False, core=None):
    """A의 B 상대 승률. 시작 단어를 같은 시드로 고정하고 A가 선공/후공을 반반 맡는다."""
    core = core or WordChainCore(words, dueum=dueum)
    rng = np.random.default_rng(seed)
    res = {"first": [0, 0], "second": [0, 0]}  # [승, 판]
    length = 0
    for g in range(n_games):
        a_first = g % 2 == 0
        if a_first:
            winner, ln = play_game(core, pol_a, pol_b, rng)
            a_won = winner == 0
        else:
            winner, ln = play_game(core, pol_b, pol_a, rng)
            a_won = winner == 1
        key = "first" if a_first else "second"
        res[key][1] += 1
        res[key][0] += int(a_won)
        length += ln
    wins = res["first"][0] + res["second"][0]
    lo, hi = wilson(wins, n_games)
    return {
        "win_rate": wins / n_games, "ci": (lo, hi),
        "first_win_rate": res["first"][0] / max(1, res["first"][1]),
        "second_win_rate": res["second"][0] / max(1, res["second"][1]),
        "avg_len": length / n_games, "n": n_games,
    }
