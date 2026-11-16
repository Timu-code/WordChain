"""소규모 어휘의 완전 탐색 최적 정책.

상태 = (이어야 할 글자 id, 사용한 단어 비트마스크). 메모이제이션으로 승패를 구한다.
단어 수가 크면 상태가 폭발하므로 노드 수 상한을 두고, 넘으면 SolveLimit을 던진다.
"""
import numpy as np


class SolveLimit(Exception):
    pass


class Minimax:
    name = "Minimax"

    def __init__(self, core, node_limit=60_000_000, seed=None):
        self.core = core
        self.node_limit = node_limit
        self.memo = {}
        self.nodes = 0
        self.rng = np.random.default_rng(seed)
        c = core
        # 글자별 후보 단어 id (허용 시작 글자 합집합)
        self.next_words = []
        for al in c.allowed:
            ids = np.concatenate([c.by_first[f] for f in al]) if al else np.zeros(0, dtype=np.int64)
            self.next_words.append([int(i) for i in ids])
        self.last = [int(x) for x in c.last]

    def wins(self, req, used):
        """req로 이어야 하고 used가 사용된 상태에서 '지금 둘 차례'인 쪽이 이기는가."""
        key = used * 4096 + req
        r = self.memo.get(key)
        if r is not None:
            return r
        self.nodes += 1
        if self.nodes > self.node_limit:
            raise SolveLimit
        res = False
        for w in self.next_words[req]:
            if used >> w & 1:
                continue
            if not self.wins(self.last[w], used | (1 << w)):
                res = True
                break
        self.memo[key] = res
        return res

    def _used_mask(self):
        m = 0
        for i in np.flatnonzero(self.core.used):
            m |= 1 << int(i)
        return m

    def act(self, core):
        assert core is self.core
        used = self._used_mask()
        cand = [int(w) for w in core.candidates()]
        win = [w for w in cand if not self.wins(self.last[w], used | (1 << w))]
        pool = win if win else cand
        return pool[int(self.rng.integers(len(pool)))]

    def first_player_wins(self, start_word):
        """시작 단어가 주어졌을 때 선공(시작 단어 다음에 두는 쪽)이 필승인가."""
        return self.wins(self.last[start_word], 1 << start_word)
