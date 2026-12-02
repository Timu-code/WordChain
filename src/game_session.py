"""사람 대 AI 대전 로직(웹 서버와 분리해 테스트할 수 있게 둔다).

- 프리셋: 어휘 + 두음법칙 + 학습된 모델(runs/<이름>/seed<n>/final.zip)을 묶어 이름으로 고른다.
- 상대: 학습 모델('ai') 또는 기준선('random', 'greedy', 'killer').
- 각 수마다 '그 수를 둔 뒤 상대에게 남는 선택지 수'와 한방 여부를 알려 준다.
- 어휘가 작으면(<= MAX_VERDICT_WORDS) minimax로 '이기는 수였는지'도 판정한다.
"""
import json
import os
import random

import numpy as np

from baselines import make_baseline
from env import ROOT, WordChainCore, load_words
from minimax import Minimax, SolveLimit

MAX_VERDICT_WORDS = 100
MIN_FIRST_OPTIONS = 3       # 자동 시작 단어: 먼저 두는 쪽의 선택지가 이 수 이상이어야 한다
VERDICT_NODE_LIMIT = 3_000_000

PRESETS = {
    "daily": dict(label="일상어 6,981단어 (두음법칙)", words="words_daily.txt", dueum=True, run="ext_daily_400k", model_seed=0),
    "v2": dict(label="5,015단어 (두음법칙)", words="words_v2.txt", dueum=True, run="exp3_v2_on"),
    "v69": dict(label="69단어 연구용 (최적해 판정)", words="words_v1_69.txt", dueum=False, run="exp2_69_used"),
    "v35": dict(label="35단어 연구용 (최적해 판정)", words="words_v1_mini.txt", dueum=False, run="exp1_M"),
}
OPPONENTS = {"ai": "AI", "greedy": "탐욕형", "killer": "한방 우선형", "random": "무작위"}

_MODELS = {}
_DEFS = None


def meaning(word):
    """단어 뜻풀이(우리말샘, data/definitions.json). 파일이나 항목이 없으면 None."""
    global _DEFS
    if _DEFS is None:
        path = os.path.join(ROOT, "data", "definitions.json")
        _DEFS = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    return _DEFS.get(word)


def _model_dir(run, seed):
    d = os.path.join(ROOT, "models", run, f"seed{seed}")   # 저장소에 올린 모델 우선
    return d if os.path.exists(os.path.join(d, "config.json")) else os.path.join(ROOT, "runs", run, f"seed{seed}")


def _load_model(run, seed=0, backend=None):
    """모델을 한 번만 읽는다. (정책, 관측 차원, used_obs 설정)을 돌려준다.
    policy.npz(src/export_policy.py로 만듦)가 있으면 numpy로 계산해 torch가 필요 없다(배포 서버).
    backend="torch"면 학습 때의 모델 파일(final.zip)을 torch로 쓴다(비교 테스트용)."""
    d = _model_dir(run, seed)
    backend = backend or ("numpy" if os.path.exists(os.path.join(d, "policy.npz")) else "torch")
    key = (run, seed, backend)
    if key not in _MODELS:
        cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
        if backend == "numpy":
            pol = NumpyPolicy(os.path.join(d, "policy.npz"))
        else:
            from sb3_contrib import MaskablePPO
            pol = TorchPolicy(MaskablePPO.load(os.path.join(d, "final"), device="cpu").policy)
        _MODELS[key] = (pol, pol.dim, cfg.get("used_obs", False))
    return _MODELS[key]


class NumpyPolicy:
    """내보낸 정책 신경망(policy.npz)을 numpy로 계산한다. 결정적: 마스크된 로짓의 최댓값(학습 라이브러리의 deterministic 선택과 같음)."""

    def __init__(self, path):
        z = np.load(path)
        n = int(z["n_layers"])
        self.layers = [(z[f"W{i}"], z[f"b{i}"]) for i in range(n)]
        self.act_fn = np.tanh if str(z["act"]) == "Tanh" else (lambda x: np.maximum(x, 0))
        self.dim = self.layers[0][0].shape[0]

    def best(self, obs, mask):
        x = obs.astype(np.float32)
        for i, (W, b) in enumerate(self.layers):
            x = x @ W + b
            if i < len(self.layers) - 1:
                x = self.act_fn(x)
        return int(np.argmax(np.where(mask, x, -np.inf)))


class TorchPolicy:
    def __init__(self, policy):
        self.policy, self.dim = policy, policy.observation_space.shape[0]

    def best(self, obs, mask):
        import torch
        with torch.no_grad():
            a, _ = self.policy.predict(obs, action_masks=mask, deterministic=True)
        return int(a)


class ModelAct:
    """모델이 core에서 수를 고른다(결정적). 관측 앞부분만 쓰는 경우도 처리한다."""

    def __init__(self, policy, dim):
        self.policy, self.dim = policy, dim

    def act(self, core):
        return self.policy.best(core.observe(core.mover)[: self.dim], core.mask())


class GameSession:
    """한 판. 사람은 항상 player 0 또는 1 중 하나이고, 시작 단어는 시스템이 둔다."""

    def __init__(self, preset="v2", opponent="ai", human_first=True, start_word=None, seed=None, model_seed=0):
        p = PRESETS[preset]
        self.preset, self.opponent_kind = preset, opponent
        self.words = load_words(p["words"])
        self.index = {w: i for i, w in enumerate(self.words)}
        if seed is None:
            seed = random.randrange(1_000_000)   # 비워 두면 임의로 정하되, 화면에 알려 같은 판을 다시 할 수 있게 한다
        self.seed = seed
        self.rng = random.Random(seed)
        self.human = 0 if human_first else 1
        if opponent == "ai":
            policy, dim, used = _load_model(p["run"], p.get("model_seed", model_seed))
            self.core = WordChainCore(self.words, dueum=p["dueum"], used_obs=used)
            self.opp = ModelAct(policy, dim)
        else:
            self.core = WordChainCore(self.words, dueum=p["dueum"])
            self.opp = make_baseline(opponent, seed)
        c = self.core
        self.mm = Minimax(c) if len(self.words) <= MAX_VERDICT_WORDS else None
        c.reset_state()
        if start_word is None:
            valid = [i for i in range(c.n) if c.eff[c.last[i]] - c.self_follow[i] >= 1]
            for _ in range(500):          # 첫 수에 한방 단어가 있으면 먼저 두는 쪽이 바로 이겨 판이 1수에 끝나므로 그런 시작은 피한다
                start = self.rng.choice(valid)
                if self._fair_start(start):
                    break
            c.reset_state()
        else:
            if start_word not in self.index:
                raise ValueError(f"이 게임의 단어 목록({len(self.words):,}개)에 없는 시작 단어입니다: {start_word}")
            start = self.index[start_word]
            if c.eff[c.last[start]] - c.self_follow[start] < 1:
                raise ValueError("이을 수 있는 단어가 없는 시작 단어입니다.")
        c.play_word(start)
        c.mover = 0
        self.log = [dict(word=self.words[start], by="start", meaning=meaning(self.words[start]))]
        self.winner = None
        if self.human != 0:
            self._ai_turn()

    # ---- 보조 ----
    def _fair_start(self, s):
        """시작 단어 s 다음에 먼저 두는 쪽이 한방 단어 없이 MIN_FIRST_OPTIONS개 이상의 선택지를 갖는가."""
        c = self.core
        c.reset_state()
        c.play_word(s)
        cand = c.candidates()
        return len(cand) >= MIN_FIRST_OPTIONS and not (c.opp_options_after(cand) == 0).any()

    def _verdict(self, w):
        """w를 두면 이기는가(최적 기준). 판정 불가면 None."""
        if self.mm is None:
            return None
        c = self.core
        used = self.mm._used_mask()
        try:
            return not self.mm.wins(self.mm.last[w], used | (1 << w))
        except SolveLimit:
            self.mm.nodes = 0
            return None

    def _explain(self, w, cand):
        c = self.core
        opp = c.opp_options_after(cand)
        mine = int(c.opp_options_after([w])[0])
        return dict(opp_after=mine, n_cand=int(len(cand)), opp_best=int(opp.min()),
                    kill=mine == 0, win=self._verdict(w))

    def _apply(self, w, by):
        c = self.core
        info = self._explain(w, c.candidates())
        c.play_word(w)
        c.mover = 1 - c.mover
        self.log.append(dict(word=self.words[w], by=by, meaning=meaning(self.words[w]), **info))
        if c.n_options() == 0:
            self.winner = by

    def _ai_turn(self):
        c = self.core
        if c.n_options() == 0:
            return
        self.mm_reset()
        self._apply(self.opp.act(c), "ai")

    def mm_reset(self):
        if self.mm is not None:
            self.mm.memo.clear()
            self.mm.nodes = 0

    # ---- 외부 인터페이스 ----
    def hints(self, prefix="", limit=30):
        c = self.core
        out = [self.words[i] for i in c.candidates() if self.words[i].startswith(prefix)]
        return out[:limit], len(out)

    def human_move(self, word):
        c = self.core
        if self.winner:
            raise ValueError("이미 끝난 게임입니다.")
        if word not in self.index:
            raise ValueError(f"이 게임의 단어 목록({len(self.words):,}개)에 없는 단어입니다. 실제 단어여도 입력할 수 없고, AI도 같은 목록만 씁니다.")
        w = self.index[word]
        if c.used[w]:
            raise ValueError("이미 사용한 단어입니다.")
        if not c.mask()[w]:
            raise ValueError("이을 수 없는 단어입니다.")
        self.mm_reset()
        self._apply(w, "human")
        if not self.winner:
            self._ai_turn()

    def state(self):
        c = self.core
        req = None
        if c.req is not None:
            chars = sorted(c.char_id, key=c.char_id.get)
            req = [chars[f] for f in c.allowed[c.req]]
        return dict(log=self.log, required=req, over=self.winner is not None,
                    winner=self.winner, n_words=len(self.words), verdict=self.mm is not None, seed=self.seed)
