"""우리말샘 JSON 덤프에서 끝말잇기용 단어 목록을 만든다.

입력:  data/raw/*.json  (우리말샘 전체 내려받기, 파일당 channel.item 배열)
출력:  data/words_*.txt (한 줄에 단어 하나), data/README.md (필터 개수 로그)

출처: 국립국어원 우리말샘 (CC BY-SA 2.0 KR). 용례 문장은 저장하지 않고
존재 여부만 필터 판단에 쓴다.
"""
import glob
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data")
SEED = 0
HANGUL = re.compile(r"[가-힣]{2,}")

# 명세서 3.2절의 기대 개수 (검증용)
EXPECTED = {
    "0 전체 의미 항목": 1229530,
    "1 word_unit=어휘": 783208,
    "2 pos=명사": 591496,
    "3 type=일반어": 459798,
    "4 region_info 없음": 459777,
    "5 한글 2자 이상 고유 단어": 105525,
}


def read_raw():
    """파일 하나씩 읽어 단계별 개수와 단어별 집계를 만든다."""
    counts = Counter()
    info = {}
    files = sorted(glob.glob(os.path.join(RAW, "*.json")))
    if not files:
        sys.exit(f"{RAW} 에 JSON 파일이 없습니다.")
    for path in files:
        with open(path, encoding="utf-8") as f:
            items = json.load(f)["channel"]["item"]
        for it in items:
            wi, si = it["wordinfo"], it["senseinfo"]
            counts["0 전체 의미 항목"] += 1
            if wi.get("word_unit") != "어휘":
                continue
            counts["1 word_unit=어휘"] += 1
            if si.get("pos") != "명사":
                continue
            counts["2 pos=명사"] += 1
            if si.get("type") != "일반어":
                continue
            counts["3 type=일반어"] += 1
            if "region_info" in si:
                continue
            counts["4 region_info 없음"] += 1
            w = wi["word"]
            if not HANGUL.fullmatch(w):
                continue
            d = info.setdefault(w, {"cats": set(), "wts": set(), "ex": False})
            d["wts"].add(wi.get("word_type"))
            for c in si.get("cat_info", []):
                d["cats"].add(c["cat"])
            if si.get("example_info"):
                d["ex"] = True
        del items
    counts["5 한글 2자 이상 고유 단어"] = len(info)
    return counts, info


def dead_ends(words):
    """끝 글자로 시작하는 (자기 자신 제외) 단어가 없는 단어."""
    first = Counter(w[0] for w in words)
    return [w for w in words if first[w[-1]] - (w[0] == w[-1]) == 0]


def stratified_split(words, n_a, n_b, rng):
    """시작 글자별 비율을 유지해 겹치지 않는 두 집합 A(n_a), B(n_b)를 뽑는다."""
    groups = defaultdict(list)
    for w in sorted(words):
        groups[w[0]].append(w)
    ra, rb = n_a / len(words), n_b / len(words)
    a, b = [], []
    for c in sorted(groups):
        g = groups[c]
        rng.shuffle(g)
        ka = int(len(g) * ra + rng.random())
        kb = int(len(g) * rb + rng.random())
        a += g[:ka]
        b += g[ka:ka + kb]
    return sorted(a), sorted(b)


def random_game_length(words, rng, n=3000):
    """무작위 대 무작위 평균 게임 길이(턴 수, 두음법칙 없음)."""
    by = defaultdict(list)
    for w in words:
        by[w[0]].append(w)
    total = 0
    for _ in range(n):
        cur = rng.choice(words)
        used = {cur}
        t = 1
        while True:
            cand = [x for x in by.get(cur[-1], []) if x not in used]
            if not cand:
                break
            cur = rng.choice(cand)
            used.add(cur)
            t += 1
        total += t
    return total / n


def build_v1(core2, k, rng, fracs=(0.05, 0.075, 0.10)):
    """연결이 풍부한 글자 k개의 닫힌 부분집합 + 끝 글자가 집합 밖인 단어 일부."""
    fl = Counter(w[0] for w in core2)
    ll = Counter(w[-1] for w in core2)
    score = {c: min(fl[c], ll[c]) for c in fl if c in ll}
    top = [c for c, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))]
    s = set(top[:k])
    closed = [w for w in core2 if w[0] in s and w[-1] in s]
    outside = [w for w in core2 if w[0] in s and w[-1] not in s]
    best = None
    for frac in fracs:
        m = int(round(len(closed) * frac / (1 - frac)))
        add = rng.sample(outside, min(m, len(outside)))
        words = sorted(closed + add)
        dead = dead_ends(words)
        length = random_game_length(words, random.Random(SEED))
        ratio = len(dead) / len(words)
        ok = 0.05 <= ratio <= 0.15 and length >= 6
        rec = dict(frac=frac, words=words, n=len(words), dead=len(dead),
                   ratio=ratio, length=length, ok=ok, letters="".join(top[:k]))
        if best is None or (ok and not best["ok"]):
            best = rec
        if ok:
            break
    return best


def write_words(name, words):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(words) + "\n")
    return path


def main():
    rng = random.Random(SEED)
    counts, info = read_raw()

    log = ["## 정제 단계별 개수 (기대값과 대조)", "",
           "| 단계 | 개수 | 기대값 | 결과 |", "|---|---|---|---|"]
    all_ok = True
    for k, exp in EXPECTED.items():
        ok = counts[k] == exp
        all_ok &= ok
        log.append(f"| {k} | {counts[k]:,} | {exp:,} | {'OK' if ok else 'MISMATCH'} |")

    core = sorted(w for w, d in info.items()
                  if not d["cats"] and d["wts"] and d["wts"] <= {"고유어", "한자어"}
                  and 2 <= len(w) <= 4)
    core2 = sorted(w for w in core if info[w]["ex"])
    log += ["", "## 품질 필터", "",
            f"- 5단계 한방 단어: {len(dead_ends(list(info))):,}",
            f"- Core: {len(core):,} (기대 31,641)",
            f"- Core2: {len(core2):,} (기대 12,674)",
            f"- Core2 한방 단어: {len(dead_ends(core2)):,}"
            f" ({len(dead_ends(core2)) / len(core2) * 100:.1f}%)",
            f"- Core2 시작 글자 종류: {len({w[0] for w in core2})}"]
    all_ok &= (len(core) == 31641 and len(core2) == 12674)

    v2, holdout = stratified_split(core2, 5000, 2000, rng)
    v1 = build_v1(core2, 20, rng)
    mini = build_v1(core2, 6, rng)

    paths = {
        "words_full_core2.txt": core2, "words_v2.txt": v2,
        "words_holdout.txt": holdout, "words_v1.txt": v1["words"],
        "words_v1_mini.txt": mini["words"],
    }
    for name, ws in paths.items():
        write_words(name, ws)

    log += ["", "## 데이터셋 버전", "", "| 파일 | 단어 수 | 비고 |", "|---|---|---|"]
    log.append(f"| words_full_core2.txt | {len(core2):,} | Core2 전체 |")
    log.append(f"| words_v2.txt | {len(v2):,} | Core2 층화 추출(시드 {SEED}) |")
    log.append(f"| words_holdout.txt | {len(holdout):,} | v2와 겹치지 않음: "
               f"{len(set(v2) & set(holdout))}개 겹침 |")
    for nm, r in (("words_v1.txt", v1), ("words_v1_mini.txt", mini)):
        log.append(f"| {nm} | {r['n']} | 글자 {r['letters']}, 집합 밖 추가 비율 {r['frac']}, "
                   f"한방 {r['dead']}개({r['ratio'] * 100:.1f}%), "
                   f"무작위 대전 평균 {r['length']:.1f}턴, 기준 {'충족' if r['ok'] else '미충족'} |")

    readme = ["# 단어 데이터", "",
              "출처: 국립국어원 우리말샘 (CC BY-SA 2.0 KR), 전체 내려받기 JSON 20261004.",
              "변형물(이 폴더의 `words_*.txt`)도 같은 라이선스(CC BY-SA 2.0 KR)로 공유해야 한다.",
              "용례 문장은 저장·사용하지 않았다(존재 여부만 필터에 사용).",
              f"생성: `python src/data_build.py`, 시드 {SEED}.", ""] + log
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(readme) + "\n")

    print("\n".join(log))
    print("\n전체 기대값 일치:", all_ok)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
