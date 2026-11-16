"""minimax로 정확히 풀 수 있는 어휘 크기 한계 탐색 (k가 큰 쪽). 단어 수보다 구조가 좌우하는지 본다."""
import random
import sys
import time

sys.path.insert(0, __file__.rsplit("src", 1)[0] + "src")
from data_build import build_v1  # noqa: E402
from env import WordChainCore, load_words  # noqa: E402
from minimax import Minimax, SolveLimit  # noqa: E402

out = open(__file__.rsplit("src", 1)[0] + "results/analyze_solve_limit.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=out, flush=True)


core2 = load_words("words_full_core2.txt")
P("k, 단어 수, 풀이한 시작 단어 수/시도, 노드(M), 시간, 상태 | 노드 한도 40M, 시도당 시작 단어 5개")
for k in (9, 11, 12, 14, 16, 20):
    for seed in (0, 1):
        r = build_v1(core2, k, random.Random(seed), fracs=(0.05,))
        ws = r["words"]
        c = WordChainCore(ws)
        m = Minimax(c, node_limit=40_000_000, seed=0)
        starts = [w for w in range(c.n) if c.eff[c.last[w]] - c.self_follow[w] >= 1][:5]
        t0 = time.time()
        solved, status = 0, "ok"
        for w in starts:
            try:
                m.first_player_wins(w)
                solved += 1
            except SolveLimit:
                status = "한도 초과"
                break
        P(f"k={k:2d} seed={seed}: 단어 {len(ws):3d}, 한방 {r['dead']:2d}, 풀이 {solved}/{len(starts)}, "
          f"노드 {m.nodes / 1e6:.1f}M, {time.time() - t0:.0f}s, {status}")
P("done")
