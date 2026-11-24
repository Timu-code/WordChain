"""35~47단어 크기에서 선공 필승 비율(게임 구조)이 서로 다른 어휘를 찾아 저장한다 (35단어 구조 확인 실험용).

기존 build_v1은 연결이 풍부한 글자 상위 k개로 어휘를 만들어 구조가 비슷하다. 여기서는 상위 글자 중에서
글자 조합을 무작위로 바꿔 후보를 많이 만든 뒤, minimax로 모든 시작 단어를 풀어 선공 필승 비율 p를 구하고
p가 가장 낮은 것 / 중간 / 가장 높은 것 세 개를 고른다.

사용: python src/build_structure_vocab.py [--minutes 25]
결과: data/words_str_p<p%>.txt 3개, results/structure_vocab_scan.md / .json
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_solvable_vocab as bsv  # noqa: E402
from data_build import dead_ends, random_game_length  # noqa: E402
from env import ROOT, load_words  # noqa: E402

N_MIN, N_MAX = 33, 47


def make_candidate(core2, rng, top):
    """상위 글자 중 k개를 무작위로 골라 닫힌 부분집합 + 집합 밖 끝 글자 단어 5~10%."""
    k = rng.choice((5, 6, 7, 8))
    s = set(rng.sample(top, k))
    closed = [w for w in core2 if w[0] in s and w[-1] in s]
    outside = [w for w in core2 if w[0] in s and w[-1] not in s]
    if not closed:
        return None
    frac = rng.uniform(0.05, 0.10)
    m = int(round(len(closed) * frac / (1 - frac)))
    words = sorted(closed + rng.sample(outside, min(m, len(outside))))
    if not N_MIN <= len(words) <= N_MAX:
        return None
    ratio = len(dead_ends(words)) / len(words)
    length = random_game_length(words, random.Random(0), n=1000)
    if not (0.05 <= ratio <= 0.15 and length >= 6):
        return None
    return dict(words=words, letters="".join(sorted(s)), dead_ratio=ratio, length=length)


def select(cands, min_gap=0.05):
    """p가 가장 낮은 것, 가장 높은 것, 그 사이에서 중간값에 가장 가까운 것을 고른다(서로 p가 min_gap 이상 차이)."""
    cs = sorted(cands, key=lambda c: c["p"])
    if len(cs) < 3:
        return cs
    lo, hi = cs[0], cs[-1]
    mid_target = (lo["p"] + hi["p"]) / 2
    pool = [c for c in cs if abs(c["p"] - lo["p"]) >= min_gap and abs(c["p"] - hi["p"]) >= min_gap]
    mid = min(pool, key=lambda c: abs(c["p"] - mid_target)) if pool else cs[len(cs) // 2]
    return [lo, mid, hi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    bsv.NODE_LIMIT, bsv.ATTEMPT_SECONDS = 3_000_000, 90
    core2 = load_words("words_full_core2.txt")
    fl, ll = Counter(w[0] for w in core2), Counter(w[-1] for w in core2)
    score = {c: min(fl[c], ll[c]) for c in fl if c in ll}
    top = [c for c, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))[:30]]
    rng = random.Random(args.seed)
    seen, cands, tries, fails = set(), [], 0, 0
    t0 = time.time()
    while time.time() - t0 < args.minutes * 60 and len(cands) < 30:
        tries += 1
        c = make_candidate(core2, rng, top)
        if c is None or tuple(c["words"]) in seen:
            continue
        seen.add(tuple(c["words"]))
        res, info = bsv.solve_all_starts(c["words"])
        if res is None:
            fails += 1
            continue
        c.update(p=res[1] / res[0], starts=res[0], n=len(c["words"]), seconds=round(info["seconds"], 1))
        cands.append(c)
        print(f"후보 {len(cands)}: 단어 {c['n']} 글자 {c['letters']} 한방 {c['dead_ratio']:.1%} p={c['p']:.1%} ({c['seconds']}초)", flush=True)
    chosen = select(cands)
    L = ["# 구조가 다른 소규모 어휘 탐색", "",
         f"후보 {len(cands)}개(풀이 실패 {fails}개, 시도 {tries}회, {(time.time() - t0) / 60:.0f}분). 크기 {N_MIN}~{N_MAX}단어, 한방 5~15%, 무작위 대전 평균 6턴 이상.", "",
         "| 파일 | 단어 수 | 글자 | 한방 비율 | 시작 단어 | 선공 필승 비율 p |", "|---|---|---|---|---|---|"]
    out = []
    for c in chosen:
        fn = f"words_str_p{round(c['p'] * 100)}.txt"
        open(os.path.join(ROOT, "data", fn), "w", encoding="utf-8", newline="\n").write("\n".join(c["words"]) + "\n")
        L.append(f"| {fn} | {c['n']} | {c['letters']} | {c['dead_ratio']:.1%} | {c['starts']} | **{c['p']:.1%}** |")
        out.append({k: v for k, v in c.items() if k != "words"} | {"file": fn})
    L += ["", "## 모든 후보(p 순)", ""] + [f"- 단어 {c['n']}, 글자 {c['letters']}, 한방 {c['dead_ratio']:.1%}, p={c['p']:.1%}"
                                         for c in sorted(cands, key=lambda c: c["p"])]
    open(os.path.join(ROOT, "results", "structure_vocab_scan.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    json.dump(dict(chosen=out, all=[{k: v for k, v in c.items() if k != "words"} for c in cands]),
              open(os.path.join(ROOT, "results", "structure_vocab_scan.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n".join(L[:12]), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
