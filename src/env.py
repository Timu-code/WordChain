"""끝말잇기 게임 엔진(WordChainCore)과 단일 에이전트 Gymnasium 환경(WordChainEnv).

- Core: 2인 번갈아 두는 게임 규칙. 상대 정책과 기준선이 같은 상태를 읽는다.
- Env : 학습 에이전트 1명 + 환경 안의 상대 정책. 관측은 에이전트 시점.

관측(2K+2): 이어야 할 글자 one-hot(K) + 글자별 '내가 이 글자로 끝내면 상대에게
남는 단어 수'의 로그 정규화(K) + 진행도(1) + 선공 여부(1).
행동: 단어 id. 마스크 = 이어야 할 글자로 시작하는 미사용 단어.
"""
import math
import os

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:   # 브라우저(Pyodide) 웹 대전은 WordChainCore만 쓰므로 학습용 환경 클래스 없이 동작한다
    gym = spaces = None

from rules import initial_sound_rule, is_hangul

# 행동이 수천 개인 분포에서는 float32 확률 합의 미세한 오차가 PyTorch 검증 허용치(1e-6)를 넘어 학습·평가·웹 대전이 멈출 수 있다
# (6,981단어, ext_daily_on 시드 1). NaN이 아니라 수치 오차이므로 검증만 끈다. 모든 스크립트가 env를 읽으므로 여기서 한 번에 적용한다.
try:
    import torch
    torch.distributions.Distribution.set_default_validate_args(False)
except ImportError:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OBS_MODES = ("full", "jamo", "topm")   # 관측 방식: 전체 글자 / 자모 요약 / 상위 글자 + 기타 (2.4.1절 압축 비교)
TOP_M = 64


def _jamo(ch):
    """한글 음절의 초성(0~18), 중성(0~20), 종성(0~27) 번호."""
    code = ord(ch) - 0xAC00
    return code // 588, (code % 588) // 28, code % 28


def load_words(name):
    """data/ 아래 단어 파일을 읽는다. 경로를 직접 줘도 된다."""
    path = name if os.path.isabs(name) or os.path.exists(name) else os.path.join(ROOT, "data", name)
    with open(path, encoding="utf-8") as f:
        return [w.strip() for w in f if w.strip() and not w.startswith("#")]


class WordChainCore:
    """게임 규칙. 단어 목록과 두음법칙 사용 여부로 한 번 만들고 reset으로 재사용한다."""

    def __init__(self, words, dueum=False, used_obs=False, obs_mode="full"):
        assert obs_mode in OBS_MODES, obs_mode
        self.used_obs = used_obs
        self.obs_mode = obs_mode
        self.words = list(words)
        self.n = len(self.words)
        self.dueum = dueum
        chars = sorted({w[0] for w in self.words} | {w[-1] for w in self.words})
        self.char_id = {c: i for i, c in enumerate(chars)}
        self.k = len(chars)
        self.first = np.array([self.char_id[w[0]] for w in self.words], dtype=np.int64)
        self.last = np.array([self.char_id[w[-1]] for w in self.words], dtype=np.int64)
        # 시작 글자별 단어 id
        self.by_first = [np.zeros(0, dtype=np.int64) for _ in range(self.k)]
        buckets = [[] for _ in range(self.k)]
        for i, f in enumerate(self.first):
            buckets[f].append(i)
        self.by_first = [np.array(b, dtype=np.int64) for b in buckets]
        # allowed[c]: 글자 c로 끝났을 때 다음 단어가 시작할 수 있는 글자들
        self.allowed = []
        for c in chars:
            ok = {self.char_id[c]}
            if dueum:
                d = initial_sound_rule(c)
                if d in self.char_id:
                    ok.add(self.char_id[d])
            self.allowed.append(sorted(ok))
        # affects[f]: 시작 글자 f의 단어 수가 변하면 영향받는 '끝 글자' 목록
        self.affects = [[] for _ in range(self.k)]
        for c, al in enumerate(self.allowed):
            for f in al:
                self.affects[f].append(c)
        # 단어 w를 쓴 직후 w 자신이 상대의 선택지에 포함되는지(끝 글자 c의 허용 시작에 w의 시작 글자가 있는지)
        self.self_follow = np.array(
            [self.first[i] in self.allowed[self.last[i]] for i in range(self.n)], dtype=np.int64)
        self.cnt0 = np.array([len(b) for b in self.by_first], dtype=np.int64)
        self.eff0 = np.array([self.cnt0[al].sum() for al in self.allowed], dtype=np.int64)
        self.norm = math.log1p(max(1, int(self.eff0.max())))
        self._setup_compressed()
        self.obs_dim = self.base_dim(obs_mode) + (self.n if used_obs else 0)
        self.reset_state()

    # ---- 상태 ----
    def reset_state(self):
        self.used = np.zeros(self.n, dtype=bool)
        self.cnt = self.cnt0.copy()
        self.eff = self.eff0.copy()
        self.req = None        # 이어야 하는 글자 id (None: 아직 시작 단어 없음)
        self.mover = 0
        self.n_used = 0
        self.chain = []

    def play_word(self, wid):
        """단어를 쓰고(사용 처리) 이어야 할 글자를 갱신한다. 차례는 호출한 쪽이 넘긴다."""
        self.used[wid] = True
        f = self.first[wid]
        self.cnt[f] -= 1
        for c in self.affects[f]:
            self.eff[c] -= 1
        self.req = int(self.last[wid])
        self.n_used += 1
        self.chain.append(wid)

    def mask(self):
        m = np.zeros(self.n, dtype=bool)
        if self.req is None:
            m[:] = True
        else:
            for f in self.allowed[self.req]:
                m[self.by_first[f]] = True
        m &= ~self.used
        return m

    def n_options(self):
        return 0 if self.req is None else int(self.eff[self.req])

    def candidates(self):
        return np.flatnonzero(self.mask())

    def opp_options_after(self, cand):
        """후보 단어(들)를 쓴 직후 상대에게 남는 단어 수."""
        cand = np.asarray(cand)
        return self.eff[self.last[cand]] - self.self_follow[cand]

    def _setup_compressed(self):
        """압축 관측용 글자 묶음과 정규화 상수."""
        chars = sorted(self.char_id, key=self.char_id.get)
        # intp: 브라우저(Pyodide, 32비트) numpy의 bincount는 int64 배열을 받지 않는다. 일반 PC에서는 int64와 같다.
        j = np.array([_jamo(c) if is_hangul(c) else (0, 0, 0) for c in chars], dtype=np.intp).reshape(-1, 3)
        self.cho, self.jung, self.jong = j[:, 0], j[:, 1], j[:, 2]
        self.m = min(TOP_M, self.k)
        order = np.argsort(-self.cnt0, kind="stable")        # 시작 단어가 많은 글자 순
        self.slot = np.full(self.k, self.m, dtype=np.int64)
        self.slot[order[:self.m]] = np.arange(self.m)
        lg = lambda v: math.log1p(max(1.0, float(v)))
        self.norm_cho = lg(np.bincount(self.cho, weights=self.eff0, minlength=19).max())
        self.norm_jong = lg(np.bincount(self.jong, weights=self.eff0, minlength=28).max())
        self.norm_other = lg(self.eff0[self.slot == self.m].sum())

    def base_dim(self, mode):
        return {"full": 2 * self.k, "jamo": 19 + 21 + 28 + 19 + 28, "topm": 2 * (self.m + 1)}[mode] + 2

    def observe(self, player, mode=None, used=None):
        """mode/used를 주면 그 관측 방식으로 만든다(직접 대전에서 관측 방식이 다른 모델끼리 둘 때)."""
        mode = mode or self.obs_mode
        used = self.used_obs if used is None else used
        base = self.base_dim(mode)
        obs = np.zeros(base + (self.n if used else 0), dtype=np.float32)
        eff = np.maximum(self.eff, 0)
        if mode == "full":
            if self.req is not None:
                obs[self.req] = 1.0
            obs[self.k:2 * self.k] = np.log1p(eff) / self.norm
        elif mode == "jamo":       # 이어야 할 글자의 초성·중성·종성 + 남은 수를 끝 글자의 초성별·종성별로 합산
            if self.req is not None:
                obs[self.cho[self.req]] = obs[19 + self.jung[self.req]] = obs[40 + self.jong[self.req]] = 1.0
            obs[68:87] = np.log1p(np.bincount(self.cho, weights=eff, minlength=19)) / self.norm_cho
            obs[87:115] = np.log1p(np.bincount(self.jong, weights=eff, minlength=28)) / self.norm_jong
        else:                      # topm: 시작 단어가 많은 상위 M 글자는 따로, 나머지는 '기타' 하나로
            m1 = self.m + 1
            if self.req is not None:
                obs[self.slot[self.req]] = 1.0
            top = self.slot < self.m
            obs[m1 + self.slot[top]] = np.log1p(eff[top]) / self.norm
            obs[m1 + self.m] = math.log1p(float(eff[~top].sum())) / self.norm_other
        obs[base - 2] = self.n_used / self.n
        obs[base - 1] = 1.0 if player == 0 else 0.0
        if used:
            obs[base:] = self.used
        return obs


class WordChainEnv(gym.Env if gym else object):
    """에이전트 1명 vs 환경 안의 상대 정책. 보상은 승 +1 / 패 -1 (+ 선택적 중간 보상)."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, words, opponent=None, dueum=False, shaping_lambda=0.0, seed=None, used_obs=False, obs_mode="full"):
        super().__init__()
        self.core = WordChainCore(words, dueum=dueum, used_obs=used_obs, obs_mode=obs_mode)
        self.opponent = opponent
        self.shaping_lambda = shaping_lambda
        self.rng = np.random.default_rng(seed)
        k = self.core.k
        self.observation_space = spaces.Box(0.0, 1.0, shape=(self.core.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.core.n)
        self.agent = 0
        self.last_info = {}

    def set_opponent(self, opponent):
        self.opponent = opponent

    def action_masks(self):
        return self.core.mask()

    def _start_word(self):
        """이어질 수 있는(상대 선택지 1개 이상) 시작 단어를 무작위로 고른다."""
        c = self.core
        while True:
            w = int(self.rng.integers(c.n))
            if c.eff[c.last[w]] - c.self_follow[w] >= 1:
                return w

    def _opponent_turns(self):
        """에이전트 차례가 오거나 게임이 끝날 때까지 상대가 둔다. 반환: 상대가 졌으면 True."""
        c = self.core
        while c.mover != self.agent:
            if c.n_options() == 0:
                return "opp_lost"
            wid = self.opponent.act(c)
            c.play_word(wid)
            c.mover = 1 - c.mover
        return None

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.core
        if hasattr(self.opponent, "on_reset"):
            self.opponent.on_reset(self.rng)
        while True:
            c.reset_state()
            self.agent = int(self.rng.integers(2))
            c.play_word(self._start_word())
            c.mover = 0
            res = self._opponent_turns()
            # 리셋 직후 바로 끝나는 판은 버린다
            if res is None and c.n_options() > 0:
                break
        self.last_info = {"agent_first": self.agent == 0}
        return c.observe(self.agent), dict(self.last_info)

    def step(self, action):
        c = self.core
        action = int(action)
        assert c.mask()[action], f"불가능한 행동: {c.words[action]}"
        c.play_word(action)
        c.mover = 1 - c.mover
        reward = 0.0
        info = dict(self.last_info)
        opp_opts = c.n_options()
        if self.shaping_lambda:
            # 스텝당 최대 λ가 되도록 로그를 최대값으로 정규화(보상 합이 승패 ±1을 넘지 않게)
            reward -= self.shaping_lambda * math.log1p(opp_opts) / c.norm
        if opp_opts == 0:
            info["result"] = "win"
            return c.observe(self.agent), reward + 1.0, True, False, info
        self._opponent_turns_step()
        if c.n_options() == 0:
            info["result"] = "loss"
            return c.observe(self.agent), reward - 1.0, True, False, info
        return c.observe(self.agent), reward, False, False, info

    def _opponent_turns_step(self):
        c = self.core
        wid = self.opponent.act(c)
        c.play_word(wid)
        c.mover = 1 - c.mover

    def render(self):
        return " -> ".join(self.core.words[i] for i in self.core.chain)
