"""확장 방안 2·4번 보조 분석.

4) 두음법칙 유무에 따른 한방 단어 비율(v2 어휘, 초기 상태 기준).
2) 상대 유형(Random/Greedy-Min/Killer-First)이 이력으로 얼마나 빨리 구분되는가:
   상대가 둔 수가 '내 선택지 최소' 수였는지의 비율과 구분에 필요한 수의 길이.
"""
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("src", 1)[0] + "src")
from baselines import GreedyMin, KillerFirst, RandomPolicy  # noqa: E402
from env import WordChainCore, load_words  # noqa: E402

out = open(__file__.rsplit("src", 1)[0] + "results/analyze_ext.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=out, flush=True)


# ---- 4) 두음법칙 ----
for name in ("words_v1.txt", "words_v2.txt", "words_full_core2.txt"):
    ws = load_words(name)
    for du in (False, True):
        c = WordChainCore(ws, dueum=du)
        opp = c.eff[c.last] - c.self_follow
        P(f"[두음법칙] {name} N={len(ws)} dueum={du}: 한방 단어 {int((opp == 0).sum())}개 "
          f"({(opp == 0).mean():.1%}), 평균 상대 선택지 {opp.mean():.1f}, 중앙값 {np.median(opp):.0f}")

# ---- 2) 상대 유형 구분 ----
ws = load_words("words_v1.txt")
core = WordChainCore(ws)
types = {"Random": RandomPolicy, "Greedy-Min": GreedyMin, "Killer-First": KillerFirst}
rng = np.random.default_rng(0)
stat = {}
for nm, cls in types.items():
    pol = cls(1)
    hit = tot = 0
    for g in range(3000):
        core.reset_state()
        while True:
            w = int(rng.integers(core.n))
            if core.eff[core.last[w]] - core.self_follow[w] >= 1:
                break
        core.play_word(w)
        mover = 0
        while core.n_options() > 0:
            core.mover = mover
            cand = core.candidates()
            if mover == 1:                       # 상대 차례만 기록
                a = pol.act(core)
                o = core.opp_options_after(cand)
                chosen = int(core.opp_options_after([a])[0])
                hit += chosen == int(o.min())
                tot += 1
                core.play_word(a)
            else:                                # 나는 무작위로 둔다
                core.play_word(int(cand[rng.integers(len(cand))]))
            mover = 1 - mover
    stat[nm] = hit / tot
    P(f"[상대 유형] {nm}: '내 선택지 최소' 수를 둔 비율 {hit / tot:.3f} (상대 수 {tot}개)")
# 로그우도비로 Random vs Greedy-Min 구분에 필요한 상대 수
p_r, p_g = stat["Random"], max(stat["Greedy-Min"], 0.999)
llr_hit = math.log(p_g / p_r)
llr_miss = math.log((1 - p_g) / (1 - p_r))
exp_llr = p_g * llr_hit + (1 - p_g) * llr_miss
P(f"  Greedy-Min vs Random 구분: 상대 수 1개당 기대 로그우도비 {exp_llr:.2f} → 약 {math.ceil(3 / exp_llr)}수 관찰 시 확신(LLR>=3)")
P("done")
