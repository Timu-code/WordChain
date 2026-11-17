"""minimax로 모든 시작 단어를 정확히 풀 수 있는 소규모 어휘를 만들고, 어휘별 선공 필승 비율을 계산한다.

- 어휘는 data_build.build_v1(연결이 풍부한 글자 k개의 닫힌 부분집합 + 집합 밖 끝 글자 단어 5~10%)로 만든다.
- 글자 수 k와 시드를 바꿔 가며 후보를 만들고, 한방 비율 5~15%·무작위 대전 평균 6턴 이상을 만족하며
  모든 시작 단어가 노드 한도 안에서 풀리는 첫 후보를 채택한다.
- 메모리를 제한하기 위해 시작 단어마다 minimax 메모를 비운다(여유 메모리가 작은 PC에서도 실행 가능).

사용: python src/build_solvable_vocab.py        (결과: data/words_v1_<단어수>.txt, results/solvable_vocab.md)
"""
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_build import build_v1  # noqa: E402
from env import ROOT, WordChainCore, load_words  # noqa: E402
from minimax import Minimax, SolveLimit  # noqa: E402

# (글자 수 k, 목표 단어 수의 대략값). 실제 단어 수는 어휘마다 다르다.
TARGET_KS = [7, 10, 12]
SEEDS = range(0, 8)
NODE_LIMIT = 5_000_000      # 시작 단어 하나당 노드 한도
ATTEMPT_SECONDS = 600       # 후보 하나당 시간 한도


def solve_all_starts(words):
    """모든 시작 단어에서 '시작 단어 다음에 두는 쪽'이 필승인지 계산한다. 풀리지 않으면 None."""
    core = WordChainCore(words)
    mm = Minimax(core, node_limit=NODE_LIMIT, seed=0)
    starts = [w for w in range(core.n) if core.eff[core.last[w]] - core.self_follow[w] >= 1]
    wins, max_nodes, t0 = 0, 0, time.time()
    for w in starts:
        mm.memo.clear()
        mm.nodes = 0
        try:
            wins += int(mm.first_player_wins(w))
        except SolveLimit:
            return None, dict(reason="노드 한도 초과", solved=None)
        max_nodes = max(max_nodes, mm.nodes)
        if time.time() - t0 > ATTEMPT_SECONDS:
            return None, dict(reason="시간 한도 초과", solved=None)
    return (len(starts), wins), dict(max_nodes=max_nodes, seconds=time.time() - t0, k=core.k)


def describe(name, words, res, info, extra=""):
    n_starts, wins = res
    core = WordChainCore(words)
    opp = core.eff[core.last] - core.self_follow
    dead = int((opp == 0).sum())
    return dict(name=name, n=len(words), k=info["k"], dead=dead, dead_ratio=dead / len(words),
                starts=n_starts, first_wins=wins, p_first=wins / n_starts,
                max_nodes=info["max_nodes"], seconds=round(info["seconds"], 1), extra=extra)


def main():
    core2 = load_words("words_full_core2.txt")
    rows, attempts = [], []

    # 비교용: 기존 v1_mini
    mini = load_words("words_v1_mini.txt")
    res, info = solve_all_starts(mini)
    if res:
        rows.append(describe("words_v1_mini.txt", mini, res, info, "기존"))
        print("mini", rows[-1], flush=True)

    for k in TARGET_KS:
        chosen = None
        for seed in SEEDS:
            r = build_v1(core2, k, random.Random(seed))
            tag = f"k={k} seed={seed} 단어 {r['n']} 한방 {r['dead']}({r['ratio']:.1%}) 평균길이 {r['length']:.1f}"
            if not r["ok"]:
                attempts.append(tag + " → 기준(한방 5~15%, 평균 6턴 이상) 미충족")
                print(attempts[-1], flush=True)
                continue
            res, info = solve_all_starts(r["words"])
            if res is None:
                attempts.append(tag + f" → {info['reason']}")
                print(attempts[-1], flush=True)
                continue
            attempts.append(tag + f" → 채택 (시작 단어 {res[0]}개 전부 풀이, {info['seconds']:.0f}초)")
            print(attempts[-1], flush=True)
            fn = f"words_v1_{r['n']}.txt"
            with open(os.path.join(ROOT, "data", fn), "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(r["words"]) + "\n")
            rows.append(describe(fn, r["words"], res, info, f"k={k}, seed={seed}"))
            print(rows[-1], flush=True)
            chosen = fn
            break
        if chosen is None:
            print(f"k={k}: 풀이 가능한 후보를 찾지 못함", flush=True)

    # 결과 저장
    lines = ["# 소규모 어휘의 minimax 풀이와 선공 필승 비율", "",
             "선공 = 시작 단어 다음에 처음 두는 쪽. 완벽한 정책의 기대 승률은 선공 p, 후공 1−p(평균 50%).", "",
             "| 어휘 | 단어 수 | 글자 수 K | 한방 단어 | 시작 단어 수 | 선공 필승 | **선공 필승 비율 p** | 최대 노드 | 시간(초) | 비고 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['n']} | {r['k']} | {r['dead']} ({r['dead_ratio']:.1%}) | {r['starts']} | "
                     f"{r['first_wins']} | **{r['p_first']:.1%}** | {r['max_nodes']:,} | {r['seconds']} | {r['extra']} |")
    lines += ["", "## 후보 탐색 기록", ""] + [f"- {a}" for a in attempts]
    lines += ["", f"노드 한도 {NODE_LIMIT:,}(시작 단어당), 후보당 시간 한도 {ATTEMPT_SECONDS}초."]
    with open(os.path.join(ROOT, "results", "solvable_vocab.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(ROOT, "results", "solvable_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("done", flush=True)


if __name__ == "__main__":
    main()
