"""정책 풀 자기 대전. 학습 정책의 스냅샷을 풀에 모으고 에피소드마다 상대를 샘플링한다.

상대 샘플링(명세 6.1): 최근 체크포인트 50% / 풀의 과거 체크포인트 30% / 기준선 20%.
"""
import copy

import torch

from baselines import GreedyMin, KillerFirst, RandomPolicy


class ModelPolicy:
    """MaskablePPO 정책(또는 그 복사본)을 act(core) 인터페이스로 감싼다."""

    def __init__(self, policy, deterministic=False):
        self.policy = policy
        self.deterministic = deterministic

    def act(self, core):
        obs = core.observe(core.mover)
        with torch.no_grad():
            a, _ = self.policy.predict(obs, action_masks=core.mask(), deterministic=self.deterministic)
        return int(a)


class PolicyPool:
    def __init__(self, max_size=20):
        self.max_size = max_size
        self.snaps = []

    def add(self, policy):
        snap = copy.deepcopy(policy).to("cpu")
        snap.set_training_mode(False)
        self.snaps.append(ModelPolicy(snap))
        if len(self.snaps) > self.max_size:
            self.snaps.pop(0)

    def __len__(self):
        return len(self.snaps)


class MixedOpponent:
    """에피소드 시작 때 상대 종류를 뽑는다. 풀이 비어 있으면 기준선만 쓴다."""

    def __init__(self, pool, seed=0, p_latest=0.5, p_past=0.3):
        self.pool = pool
        self.p_latest, self.p_past = p_latest, p_past
        self.baselines = [RandomPolicy(seed), GreedyMin(seed + 1), KillerFirst(seed + 2)]
        self.cur = self.baselines[0]
        self.kind = "baseline"

    def on_reset(self, rng):
        u = rng.random()
        if len(self.pool) == 0 or u >= self.p_latest + self.p_past:
            self.cur = self.baselines[int(rng.integers(len(self.baselines)))]
            self.kind = "baseline"
        elif u < self.p_latest:
            self.cur = self.pool.snaps[-1]
            self.kind = "latest"
        else:
            self.cur = self.pool.snaps[int(rng.integers(len(self.pool)))]
            self.kind = "past"

    def act(self, core):
        return self.cur.act(core)
