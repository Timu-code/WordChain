"""확장 방안 분석용 보조 실험 (학습 없음).

1) 관측 모호성: v1_mini 위치를 무작위로 뽑아, 집계 관측(이어야 할 글자 + 글자별 남은 단어 수)이
   같은데 minimax 승패가 다른 위치의 비율을 센다. 집계 관측만 보는 정책이 어떤 가치 판단으로도
   피할 수 없는 오류율의 하한이다.
2) 최적해 한계: 어휘 크기를 키우며 minimax 노드 수와 시간을 잰다.
"""
import collections
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("src", 1)[0] + "src")
from data_build import build_v1  # noqa: E402
from env import WordChainCore, load_words  # noqa: E402
from minimax import Minimax, SolveLimit  # noqa: E402
import random  # noqa: E402

out = open(__file__.rsplit("src", 1)[0] + "results/analyze_gap.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=out, flush=True)


# ---- 1) 관측 모호성 ----
words = load_words("words_v1_mini.txt")
core = WordChainCore(words)
mm = Minimax(core, node_limit=80_000_000, seed=0)
rng = np.random.default_rng(0)
groups = collections.defaultdict(list)   # 집계 관측 키 -> [승패 라벨]
fine = collections.defaultdict(set)      # 사용 집합 전체 키 -> 승패 (일관성 점검)
n_pos = 0
t0 = time.time()
for g in range(4000):
    core.reset_state()
    while True:
        w = int(rng.integers(core.n))
        if core.eff[core.last[w]] - core.self_follow[w] >= 1:
            break
    core.play_word(w)
    while core.n_options() > 0:
        used = mm._used_mask()
        label = mm.wins(core.req, used)           # 지금 둘 차례가 이기는가
        key = (core.req, tuple(core.eff.tolist()))
        groups[key].append(label)
        fine[(core.req, used)].add(label)
        n_pos += 1
        cand = core.candidates()
        core.play_word(int(cand[rng.integers(len(cand))]))
amb = 0
multi = 0
for key, labs in groups.items():
    c = collections.Counter(labs)
    if len(c) > 1:
        multi += 1
    amb += len(labs) - max(c.values())
P(f"[관측 모호성] 위치 {n_pos}개, 서로 다른 집계 관측 {len(groups)}개, ({time.time() - t0:.0f}s)")
P(f"  라벨이 갈리는 관측 {multi}개 ({multi / len(groups):.1%})")
P(f"  집계 관측만으로 승패를 맞히는 정확도 상한: {1 - amb / n_pos:.3f} (최악 오류율 하한 {amb / n_pos:.3f})")
P(f"  전체 사용 집합 키로는 일관성: {sum(len(v) > 1 for v in fine.values())}개 불일치(0이어야 함)")
win_rate = sum(l for ls in groups.values() for l in ls) / n_pos
P(f"  전체 위치 중 '지금 둘 차례가 이김' 비율 {win_rate:.3f}")

# ---- 2) 최적해 한계 ----
core2 = load_words("words_full_core2.txt")
P("\n[minimax 한계] k=닫힌 부분집합 글자 수, 시작 단어 5개 풀이, 노드 한도 30M")
for k in (4, 5, 6, 7, 8, 10):
    r = build_v1(core2, k, random.Random(0))
    ws = r["words"]
    c = WordChainCore(ws)
    m = Minimax(c, node_limit=30_000_000, seed=0)
    t0 = time.time()
    solved = 0
    status = "ok"
    starts = [w for w in range(c.n) if c.eff[c.last[w]] - c.self_follow[w] >= 1][:5]
    for w in starts:
        try:
            m.first_player_wins(w)
            solved += 1
        except SolveLimit:
            status = "한도 초과"
            break
    P(f"  k={k:2d}: 단어 {len(ws):3d}개, 풀이 {solved}/{len(starts)}, 노드 {m.nodes:,}, {time.time() - t0:.0f}s, {status}")
    if status != "ok":
        break
P("done")
