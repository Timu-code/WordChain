"""기준선 쌍 대결 승률표와 minimax 최적해 점검 (명세 4.2~4.4)."""
import csv
import os
import time

import numpy as np

from baselines import GreedyMin, KillerFirst, RandomPolicy
from env import WordChainCore, load_words
from evaluate import play
from minimax import Minimax, SolveLimit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)


def matrix(words, dueum, n_games, tag, rows, extra=None, core=None):
    pols = {"Random": RandomPolicy(1), "Greedy-Min": GreedyMin(2), "Killer-First": KillerFirst(3)}
    if extra:
        pols.update(extra)
    core = core or WordChainCore(words, dueum=dueum)
    names = list(pols)
    for a in names:
        for b in names:
            if a == b:
                continue
            r = play(pols[a], pols[b], words, n_games=n_games, seed=0, core=core)
            rows.append(dict(set=tag, a=a, b=b, win_rate=round(r["win_rate"], 4),
                             ci_lo=round(r["ci"][0], 4), ci_hi=round(r["ci"][1], 4),
                             first=round(r["first_win_rate"], 4), second=round(r["second_win_rate"], 4),
                             avg_len=round(r["avg_len"], 2), n=n_games))
            print(tag, f"{a:>12} vs {b:<12} {r['win_rate']:.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}] "
                  f"선 {r['first_win_rate']:.3f} 후 {r['second_win_rate']:.3f} len {r['avg_len']:.1f}", flush=True)


def main():
    rows = []
    # minimax: v1_mini에서 시작 상태별 필승 여부와 계산 한계
    mini = load_words("words_v1_mini.txt")
    core = WordChainCore(mini, dueum=False)
    mm = Minimax(core, node_limit=60_000_000, seed=4)
    t0 = time.time()
    first_wins = 0
    solved = 0
    for w in range(core.n):
        if core.eff[core.last[w]] - core.self_follow[w] < 1:
            continue
        try:
            first_wins += int(mm.first_player_wins(w))
            solved += 1
        except SolveLimit:
            print("minimax 한계 도달", w)
            break
    print(f"[minimax v1_mini N={core.n}] 시작 단어 {solved}개 풀이, 선공(시작 단어 다음) 필승 {first_wins}개 "
          f"({first_wins / max(1, solved):.1%}), 노드 {mm.nodes:,}, {time.time() - t0:.1f}s", flush=True)
    matrix(mini, False, 1000, "v1_mini", rows, extra={"Minimax": mm}, core=core)
    matrix(load_words("words_v1.txt"), False, 1000, "v1", rows)
    matrix(load_words("words_v2.txt"), True, 1000, "v2_dueum", rows)
    with open(os.path.join(OUT, "baseline_matrix.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
