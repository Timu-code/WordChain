"""기준선 상대. 모두 act(core) -> 단어 id 인터페이스를 따른다.

기준선은 게임 엔진 상태(사용한 단어, 남은 단어 수)를 직접 읽는다. 학습 에이전트가
보는 관측보다 정보가 많다는 점을 보고서에 명시한다.
"""
import numpy as np


class RandomPolicy:
    name = "Random"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, core):
        cand = core.candidates()
        return int(cand[self.rng.integers(len(cand))])


class GreedyMin:
    """내 수 직후 상대에게 남는 단어 수가 가장 적은 단어. 동점이면 무작위."""
    name = "Greedy-Min"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, core):
        cand = core.candidates()
        opp = core.opp_options_after(cand)
        best = cand[opp == opp.min()]
        return int(best[self.rng.integers(len(best))])


class KillerFirst:
    """상대가 이을 수 없는 '한방 단어'가 있으면 그것, 없으면 무작위."""
    name = "Killer-First"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, core):
        cand = core.candidates()
        opp = core.opp_options_after(cand)
        kill = cand[opp == 0]
        pool = kill if len(kill) else cand
        return int(pool[self.rng.integers(len(pool))])


def make_baseline(name, seed=None):
    return {"random": RandomPolicy, "greedy": GreedyMin, "killer": KillerFirst}[name](seed)
